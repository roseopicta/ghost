"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Maximization of likelihood using EM algorithm
"""

from typing import Optional

import jax
import jax.numpy as jnp
from tqdm.auto import tqdm

from ghost.gaussian_utils import make_physical
from ghost.tomography.common import (
    latent_vars_posterior_parameters_batched,
    log_likelihood,
)


def estimate(
    samples: jnp.ndarray,
    measured_modes: jnp.ndarray,
    max_iterations: int = 1000,
    convergence_threshold: float = 0,
    enforce_physicality: bool = True,
    sigma_init: Optional[jnp.ndarray] = None
):
    num_modes = measured_modes.shape[2] // 2
    dim = 2 * num_modes
    if sigma_init is not None:
        sigma = sigma_init
    else:
        sigma = jnp.eye(dim)
    num_samples = sum(s.shape[0] for s in samples)

    progress = tqdm(range(max_iterations), desc="Optimizing (EM)...", leave=True)

    @jax.jit
    def posterior_params_fn(sigma, samples):
        return latent_vars_posterior_parameters_batched(sigma, samples, measured_modes)

    @jax.jit
    def EM_step(sigma):
        # E
        mu, sigma_post = posterior_params_fn(sigma, samples)
        T = (samples.shape[1] * sigma_post + jnp.einsum("bnd,bne->bde", mu, mu)).sum(
            axis=0
        )
        sigma = T / num_samples
        if enforce_physicality:
            sigma = make_physical(sigma)
        ll = log_likelihood(sigma, samples, measured_modes)
        return sigma, ll

    prev_ll = 0
    for it in progress:
        sigma, ll = EM_step(sigma)
        if abs(ll - prev_ll) < convergence_threshold:
            break
        prev_ll = ll

        if it % 10 == 0:
            progress.set_postfix(ll=ll)
    return sigma
