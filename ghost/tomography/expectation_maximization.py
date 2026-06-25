"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Maximization of likelihood using EM algorithm
"""

from typing import Tuple

import jax
import jax.numpy as jnp
from tqdm.auto import tqdm

from ghost.gaussian_utils import make_physical
from ghost.tomography.likelihood_maximization import log_likelihood


def latent_samples_posterior_parameters(
    sigma: jnp.ndarray, q: jnp.ndarray, p: jnp.ndarray, regularization: float = 0.0
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    # r = jnp.linalg.inv(p @ sigma @ p.T)
    # sigma_p_r = sigma @ p.T @ r
    sigma_p_r = jnp.linalg.solve(p @ sigma @ p.T, p @ sigma.T).T
    mu = q @ sigma_p_r.T
    sigma = sigma - sigma_p_r @ p @ sigma
    sigma += regularization * jnp.eye(sigma.shape[0])
    return mu, sigma


def estimate(
    samples: jnp.ndarray,
    projectors: jnp.ndarray,
    max_iterations: int = 2000,
    convergence_threshold: float = 1e-3,
    enforce_physicality: bool = True,
):
    num_modes = projectors.shape[2] // 2
    dim = 2 * num_modes
    sigma = jnp.eye(dim)
    num_samples = sum(s.shape[0] for s in samples)

    progress = tqdm(range(max_iterations), desc="Optimizing (EM)...", leave=True)

    prev_ll = 0
    for it in progress:
        # E
        def term(p, q):
            p_mu, p_sigma = latent_samples_posterior_parameters(sigma, q, p)
            return q.shape[0] * p_sigma + p_mu.T @ p_mu

        T = jax.vmap(term)(projectors, samples).sum(axis=0)

        # M
        sigma = T / num_samples
        if enforce_physicality:
            sigma = make_physical(sigma)
        ll = log_likelihood(sigma, samples, projectors)
        if abs(ll - prev_ll) < convergence_threshold:
            break
        prev_ll = ll

        if it % 10 == 0:
            progress.set_postfix(ll=ll)
    return sigma
