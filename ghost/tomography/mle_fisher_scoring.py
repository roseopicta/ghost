"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Direct maximization of likelihood using Fisher scoring
"""

import jax
import jax.numpy as jnp
import numpy as np
from tqdm.auto import tqdm

from ghost.tomography.common import (
    empirical_covariances,
    log_likelihood_from_covariances,
    prepare_holdout_set,
)
from ghost.tomography.parametrization import GibbsParametrization, Parametrization


def estimate(
    samples: jnp.ndarray,
    measured_modes: jnp.ndarray,
    num_steps: int = 50,
    min_steps_before_abort: int = 10,
    convergence_threshold: float = 0,
    seed: int = 0,
    parameterization_cls: Parametrization = GibbsParametrization,
    holdout_fraction: float = 0.0,
    checkpointing_interval: int = 0,
    damping: float = 1e-3,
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

    def measured_covariances(theta):
        return (
            measured_modes @ param.sigma(theta) @ jnp.swapaxes(measured_modes, -1, -2)
        )

    def log_likelihoods(theta):
        sigma = param.sigma(theta)
        ll = log_likelihood_from_covariances(
            sigma, covariances, measured_modes, num_samples
        )
        holdout_ll = log_likelihood_from_covariances(
            sigma, holdout_covariances, measured_modes, num_holdout_samples
        )
        return ll, holdout_ll

    @jax.jit
    def step(theta):
        model = measured_covariances(theta)
        jacobian = jax.jacfwd(measured_covariances)(theta)
        whitening = jnp.linalg.inv(jnp.linalg.cholesky(model))
        residuals = whitening @ (covariances - model) @ jnp.swapaxes(whitening, -1, -2)
        jacobian = jnp.einsum("bij,bjkp,blk->bilp", whitening, jacobian, whitening)
        jacobian = jacobian.reshape(-1, num_parameters)
        fisher_info_matrix = jacobian.T @ jacobian
        gradient = jacobian.T @ residuals.reshape(-1)
        scale = jnp.trace(fisher_info_matrix) / num_parameters
        damped = fisher_info_matrix + damping * scale * jnp.eye(num_parameters)
        theta = theta + jnp.linalg.solve(damped, gradient)
        return theta, *log_likelihoods(theta)

    progress = tqdm(
        range(num_steps), desc="Optimizing (Fisher scoring)...", leave=False
    )

    prev_ll, best_holdout_ll = 0.0, -jnp.inf
    checkpoints = []
    for it in progress:
        theta, ll, holdout_ll = step(theta)
        best_holdout_ll = max(holdout_ll, best_holdout_ll)
        if abs(ll - prev_ll) < convergence_threshold:
            progress.set_postfix_str(f"{progress.postfix}, converged")
            break
        if holdout_ll < best_holdout_ll and it > min_steps_before_abort:
            progress.set_postfix_str(f"{progress.postfix}, overfitting")
            break
        prev_ll = ll
        if holdout_fraction > 0:
            progress.set_postfix(ll=ll, holdout_ll=holdout_ll)
        else:
            progress.set_postfix(ll=ll)
        if checkpointing_interval and it % checkpointing_interval == 0:
            checkpoints.append((param.sigma(theta), ll, holdout_ll))
    if checkpointing_interval:
        return checkpoints
    return param.sigma(theta)
