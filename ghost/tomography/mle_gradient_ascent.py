"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Direct maximization of likelihood using gradient ascent
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from tqdm.auto import tqdm

from ghost.tomography.common import (
    empirical_covariances,
    log_likelihood_from_covariances,
    prepare_holdout_set,
)
from ghost.tomography.parametrization import Parametrization, GibbsParametrization


def estimate(
    samples: jnp.ndarray,
    measured_modes: jnp.ndarray,
    optimizer: str = "lbfgs",
    max_iterations: int = 2_000,
    min_iterations_before_abort: int = 100,
    convergence_threshold: float = 0,
    seed: int = 0,
    parameterization_cls: Parametrization = GibbsParametrization,
    holdout_fraction: float = 0.0,
    checkpointing_interval: int = 0,
    adam_lr: float = 0.05,
    lbfgs_patience: int = 20,
) -> np.ndarray:
    # "lbfgs" converges in far fewer iterations; "adam", with its learning rate
    # lr, is kept as it was for benchmarking.
    valid_optimizers = ["lbfgs", "adam"]
    if optimizer not in valid_optimizers:
        raise ValueError(
            f"Invalid optimizer argument. Must be one of {valid_optimizers}, received: {optimizer}"
        )
    use_lbfgs = optimizer == "lbfgs"

    num_modes = measured_modes.shape[2] // 2
    param = parameterization_cls(num_modes)

    num_parameters = param.dimension
    key = jax.random.PRNGKey(seed)
    theta = jax.random.normal(key, (num_parameters,), dtype=jnp.float32) * 0.1

    samples, holdout_samples = prepare_holdout_set(samples, holdout_fraction, key)
    num_samples, num_holdout_samples = samples.shape[1], holdout_samples.shape[1]
    covariances = empirical_covariances(samples)
    holdout_covariances = empirical_covariances(holdout_samples)

    def loss_fn(theta):
        return -log_likelihood_from_covariances(
            param.sigma(theta), covariances, measured_modes, num_samples
        )

    loss_scale = 1.0 / max(num_samples * measured_modes.shape[0], 1)

    def scaled_loss_fn(theta):
        return loss_scale * loss_fn(theta)

    @jax.jit
    def adam_update_step(theta, opt_state):
        loss, grads = jax.value_and_grad(loss_fn)(theta)
        grads = jnp.conj(grads)
        updates, opt_state = optimizer.update(grads, opt_state, theta)
        theta = optax.apply_updates(theta, updates)
        holdout_ll = log_likelihood_from_covariances(
            param.sigma(theta), holdout_covariances, measured_modes, num_holdout_samples
        )
        return theta, opt_state, -loss, holdout_ll

    @jax.jit
    def lbfgs_update_step(theta, opt_state):
        loss, grads = optax.value_and_grad_from_state(scaled_loss_fn)(
            theta, state=opt_state
        )
        updates, opt_state = optimizer.update(
            grads, opt_state, theta, value=loss, grad=grads, value_fn=scaled_loss_fn
        )
        theta = optax.apply_updates(theta, updates)
        holdout_ll = log_likelihood_from_covariances(
            param.sigma(theta), holdout_covariances, measured_modes, num_holdout_samples
        )
        return theta, opt_state, -loss / loss_scale, holdout_ll

    if use_lbfgs:
        optimizer = optax.lbfgs()
        update_step = lbfgs_update_step
    else:
        optimizer = optax.adam(learning_rate=adam_lr)
        update_step = adam_update_step
    opt_state = optimizer.init(theta)
    progress = tqdm(
        range(max_iterations),
        desc=f"Optimizing ({'L-BFGS' if use_lbfgs else 'Adam'})...",
        leave=False,
    )
    checkpoints = []
    prev_ll, best_ll, best_holdout_ll, best_theta = 0.0, -jnp.inf, -jnp.inf, None

    for it in progress:
        previous_theta = theta
        theta, opt_state, ll, holdout_ll = update_step(theta, opt_state)
        # Allow a few more iterations for L-BFGS, which is not strictly monotone
        if use_lbfgs:
            if ll > best_ll:
                best_ll, best_theta, best_iteration = ll, previous_theta, it
            elif it - best_iteration >= lbfgs_patience:
                progress.set_postfix_str(f"{progress.postfix}, converged")
                break
        best_holdout_ll = max(holdout_ll, best_holdout_ll)
        if abs(ll - prev_ll) < convergence_threshold:
            progress.set_postfix_str(f"{progress.postfix}, converged")
            break
        if holdout_ll < best_holdout_ll  and it > min_iterations_before_abort:
            progress.set_postfix_str(f"{progress.postfix}, overfitting")
            break
        prev_ll = ll
        if it % 10 == 0:
            if holdout_fraction > 0:
                progress.set_postfix(ll=ll, holdout_ll=holdout_ll)
            else:
                progress.set_postfix(ll=ll)
        if checkpointing_interval and it % checkpointing_interval == 0:
            checkpoints.append((param.sigma(theta), ll, holdout_ll))
    if checkpointing_interval:
        return checkpoints
    if use_lbfgs and best_ll > -jnp.inf:
        theta = best_theta
    return param.sigma(theta)
