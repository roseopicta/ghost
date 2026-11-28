"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Maximization of likelihood using EM algorithm
"""

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
from tqdm.auto import tqdm

from ghost.gaussian_utils import clip_symplectic_eigenvalues
from ghost.tomography.common import (
    empirical_covariances,
    latent_vars_posterior_second_moments,
    log_likelihood_from_covariances,
    prepare_holdout_set,
)


def estimate(
    samples: jnp.ndarray,
    measured_modes: jnp.ndarray,
    max_iterations: int = 1000,
    min_iterations_before_abort: int = 100,
    convergence_threshold: float = 0,
    holdout_fraction: float = 0.0,
    sigma_init: Optional[jnp.ndarray] = None,
    seed: int = 0,
    enforce_physicality: bool=True,
    diagnostic_step_size: int = 0,
):
    num_modes = measured_modes.shape[2] // 2

    key = jax.random.PRNGKey(seed)
    sigma = jnp.eye(2 * num_modes) if sigma_init is None else sigma_init
    samples, holdout_samples = prepare_holdout_set(samples, holdout_fraction, key)

    num_samples, num_holdout_samples = samples.shape[1], holdout_samples.shape[1]
    covariances = empirical_covariances(samples)
    holdout_covariances = empirical_covariances(holdout_samples)

    progress = tqdm(range(max_iterations), desc="Optimizing (EM)...", leave=False)

    @jax.jit
    def EM_step(sigma) -> Tuple[jnp.ndarray, float, float]:
        # E
        second_moments = latent_vars_posterior_second_moments(
            sigma, covariances, measured_modes
        )
        # M
        T = second_moments.mean(axis=0)
        sigma = 0.5 * (T + T.T)
        if enforce_physicality:
            sigma = clip_symplectic_eigenvalues(sigma)

        ll = log_likelihood_from_covariances(
            sigma, covariances, measured_modes, num_samples
        )
        holdout_ll = log_likelihood_from_covariances(
            sigma, holdout_covariances, measured_modes, num_holdout_samples
        )
        return sigma, ll, holdout_ll

    prev_ll = 0
    best_holdout_ll = -jnp.inf
    diagnostic = []
    for it in progress:
        sigma, ll, holdout_ll = EM_step(sigma)
        best_holdout_ll = max(holdout_ll, best_holdout_ll)
        if abs(ll - prev_ll) < convergence_threshold:
            progress.set_postfix_str(f"{progress.postfix}, converged")
            break
        if holdout_ll < best_holdout_ll and it > min_iterations_before_abort:
            progress.set_postfix_str(f"{progress.postfix}, overfitting")
            break
        prev_ll = ll

        if diagnostic_step_size and it % diagnostic_step_size == 0:
            diagnostic.append((sigma, ll, holdout_ll))

        if it % 10 == 0:
            if holdout_fraction > 0:
                progress.set_postfix(ll=ll, holdout_ll=holdout_ll)
            else:
                progress.set_postfix(ll=ll)
    if diagnostic_step_size:
        return diagnostic
    return sigma
