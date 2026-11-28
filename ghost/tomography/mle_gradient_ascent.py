"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Direct maximization of likelihood using gradient ascent (Adam)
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
    lr: float = 0.05,
    max_iterations: int = 2_000,
    min_iterations_before_abort: int = 100,
    convergence_threshold: float = 0,
    seed: int = 0,
    parameterization_cls: Parametrization = GibbsParametrization,
    holdout_fraction: float = 0.0,
    diagnostic_step_size: int = 0,
) -> np.ndarray:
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

    @jax.jit
    def update_step(theta, opt_state):
        loss, grads = jax.value_and_grad(loss_fn)(theta)
        grads = jnp.conj(grads)
        updates, opt_state = optimizer.update(grads, opt_state, theta)
        theta = optax.apply_updates(theta, updates)
        holdout_ll = log_likelihood_from_covariances(
            param.sigma(theta), holdout_covariances, measured_modes, num_holdout_samples
        )
        return theta, opt_state, -loss, holdout_ll

    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(theta)
    progress = tqdm(range(max_iterations), desc="Optimizing (Adam)...", leave=False)
    prev_ll = 0.0
    best_holdout_ll = -jnp.inf
    diagnostic = []
    for it in progress:
        theta, opt_state, ll, holdout_ll = update_step(theta, opt_state)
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
        if diagnostic_step_size and it % diagnostic_step_size == 0:
            diagnostic.append((param.sigma(theta), ll, holdout_ll))
    if diagnostic_step_size:
        return diagnostic
    return param.sigma(theta)
