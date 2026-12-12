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
    measured_spectra,
    prepare_holdout_set,
)
from ghost.tomography.parametrization import (
    GibbsParametrization,
    Parametrization,
    WilliamsonParametrization,
)


def _optimizer(
    score_fn,
    param: Parametrization,
    holdout_fn=None,
    score_scale: float = 1.0,
    optimizer: str = "lbfgs",
    num_steps: int = 2_000,
    min_steps_before_abort: int = 100,
    convergence_threshold: float = 0,
    checkpointing_interval: int = 0,
    adam_lr: float = 0.05,
    lbfgs_patience: int = 20,
    return_factors: bool = False,
):
    valid_optimizers = ["lbfgs", "adam"]
    if optimizer not in valid_optimizers:
        raise ValueError(
            f"Invalid optimizer argument. Must be one of {valid_optimizers}, received: {optimizer}"
        )
    use_lbfgs = optimizer == "lbfgs"
    opt = optax.lbfgs() if use_lbfgs else optax.adam(learning_rate=adam_lr)

    def loss_fn(theta, score_args):
        return -score_fn(theta, *score_args)

    def scaled_loss_fn(theta, score_args):
        return score_scale * loss_fn(theta, score_args)

    def holdout_score(theta):
        return holdout_fn(theta) if holdout_fn else 0.0

    @jax.jit
    def adam_update_step(theta, opt_state, score_args):
        loss, grads = jax.value_and_grad(loss_fn)(theta, score_args)
        grads = jnp.conj(grads)
        updates, opt_state = opt.update(grads, opt_state, theta)
        theta = optax.apply_updates(theta, updates)
        return theta, opt_state, -loss, holdout_score(theta)

    @jax.jit
    def lbfgs_update_step(theta, opt_state, score_args):
        loss, grads = optax.value_and_grad_from_state(scaled_loss_fn)(
            theta, score_args=score_args, state=opt_state
        )
        updates, opt_state = opt.update(
            grads,
            opt_state,
            theta,
            value=loss,
            grad=grads,
            value_fn=scaled_loss_fn,
            score_args=score_args,
        )
        theta = optax.apply_updates(theta, updates)
        return theta, opt_state, -loss / score_scale, holdout_score(theta)

    update_step = lbfgs_update_step if use_lbfgs else adam_update_step

    def run(theta, *score_args):
        opt_state = opt.init(theta)
        progress = tqdm(
            range(num_steps),
            desc=f"Optimizing ({'L-BFGS' if use_lbfgs else 'Adam'})...",
            leave=False,
        )
        checkpoints = []
        prev_ll, best_ll, best_holdout_ll, best_theta = 0.0, -jnp.inf, -jnp.inf, None

        for it in progress:
            previous_theta = theta
            theta, opt_state, ll, holdout_ll = update_step(theta, opt_state, score_args)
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
            if holdout_ll < best_holdout_ll and it > min_steps_before_abort:
                progress.set_postfix_str(f"{progress.postfix}, overfitting")
                break
            prev_ll = ll
            if it % 10 == 0:
                if holdout_fn:
                    progress.set_postfix(ll=ll, holdout_ll=holdout_ll)
                else:
                    progress.set_postfix(ll=ll)
            if checkpointing_interval and it % checkpointing_interval == 0:
                checkpoints.append((param.sigma(theta), ll, holdout_ll))
        if checkpointing_interval:
            return theta, checkpoints
        if use_lbfgs and best_ll > -jnp.inf:
            theta = best_theta
        return theta, param.factors(theta) if return_factors else param.sigma(theta)

    return run


def _initial_theta(param: Parametrization, key) -> jnp.ndarray:
    return jax.random.normal(key, (param.dimension,), dtype=jnp.float32) * 0.1


def estimate(
    samples: jnp.ndarray,
    measured_modes: jnp.ndarray,
    seed: int = 0,
    parameterization_cls: Parametrization = GibbsParametrization,
    holdout_fraction: float = 0.0,
    **solver_args,
) -> np.ndarray:
    param = parameterization_cls(measured_modes.shape[2] // 2)
    key = jax.random.PRNGKey(seed)

    samples, holdout_samples = prepare_holdout_set(samples, holdout_fraction, key)
    num_samples, num_holdout_samples = samples.shape[1], holdout_samples.shape[1]
    covariances = empirical_covariances(samples)
    holdout_covariances = empirical_covariances(holdout_samples)

    def score_fn(theta):
        return log_likelihood_from_covariances(
            param.sigma(theta), covariances, measured_modes, num_samples
        )

    def holdout_fn(theta):
        return log_likelihood_from_covariances(
            param.sigma(theta), holdout_covariances, measured_modes, num_holdout_samples
        )

    run = _optimizer(
        score_fn,
        param,
        holdout_fn=holdout_fn if holdout_fraction > 0 else None,
        score_scale=1.0 / max(num_samples * measured_modes.shape[0], 1),
        **solver_args,
    )
    return run(_initial_theta(param, key))[1]


def estimate_from_spectrum(
    spectrum: jnp.ndarray,
    measured_modes: jnp.ndarray,
    seed: int = 0,
    parameterization_cls: Parametrization = WilliamsonParametrization,
    num_reweighting_iterations: int = 0,
    return_factors: bool = True,
    use_itakura_saito_distance: bool = False,
    **optimizer_args,
):
    param = parameterization_cls(measured_modes.shape[2] // 2)
    target = 10 * jnp.log10(jnp.asarray(spectrum, dtype=jnp.float32))

    def residuals(theta):
        predicted = measured_spectra(param.sigma(theta), measured_modes)
        return 10 * jnp.log10(predicted) - target

    def score_fn(theta, whitening):
        r = residuals(theta)
        if use_itakura_saito_distance:
            # IS distance is the negative log-likelihood of a
            # zero-mean Gaussian signal whose variance is the model estimate
            ratio = 10 ** (-r / 10)
            return -jnp.sum(ratio - jnp.log(ratio) - 1)
        return -jnp.sum((r @ whitening.T) ** 2)

    run = _optimizer(
        score_fn,
        param,
        score_scale=1.0 / target.size,
        return_factors=return_factors,
        **optimizer_args,
    )
    theta = _initial_theta(param, jax.random.PRNGKey(seed))
    whitening = jnp.eye(2)
    for _ in range(num_reweighting_iterations + 1):
        theta, result = run(theta, whitening)
        r = residuals(theta)
        whitening = jnp.linalg.inv(jnp.linalg.cholesky(r.T @ r / len(r)))
    return result
