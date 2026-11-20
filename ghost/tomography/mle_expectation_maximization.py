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
    latent_vars_posterior_parameters_batched,
    log_likelihood,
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

    def get_sigma_points(s: jnp.ndarray) -> jnp.ndarray:
        # Get just enough sample points to fully capture the covariance of all measurements
        # in a given mode
        S = jnp.einsum("bni,bnj->bij", s, s) * s.shape[2] / max(s.shape[1], 1)
        w, v = jnp.linalg.eigh(S)
        return jnp.sqrt(jnp.maximum(w, 0))[:, :, None] * jnp.swapaxes(v, 1, 2)

    ll_scale, holdout_ll_scale = (
        s.shape[1] / s.shape[2] for s in (samples, holdout_samples)
    )
    samples, holdout_samples = get_sigma_points(samples), get_sigma_points(holdout_samples)
    num_samples = sum(s.shape[0] for s in samples)

    progress = tqdm(range(max_iterations), desc="Optimizing (EM)...", leave=False)

    @jax.jit
    def posterior_params_fn(sigma, samples):
        return latent_vars_posterior_parameters_batched(sigma, samples, measured_modes)

    @jax.jit
    def EM_step(sigma) -> Tuple[jnp.ndarray, float, float]:
        # E
        mu, sigma_post = posterior_params_fn(sigma, samples)
        # M
        T = (samples.shape[1] * sigma_post + jnp.einsum("bnd,bne->bde", mu, mu)).sum(
            axis=0
        )
        sigma = 0.5 * (T + T.T) / num_samples
        if enforce_physicality:
            sigma = clip_symplectic_eigenvalues(sigma)

        ll = ll_scale * log_likelihood(sigma, samples, measured_modes)
        holdout_ll = holdout_ll_scale * log_likelihood(sigma, holdout_samples, measured_modes)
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
