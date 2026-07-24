"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Gibbs sampling
"""

import jax
import jax.numpy as jnp
from tqdm.auto import tqdm

from ghost.tomography.common import (
    latent_vars_posterior_parameters,
    latent_vars_posterior_parameters_batched,
    log_likelihood,
)


def sample_inverse_wishart(
    psi: jnp.ndarray, nu: jnp.ndarray, key: jax.Array
) -> jnp.ndarray:
    d = psi.shape[0]
    psi_inv = jnp.linalg.inv(psi)
    L = jnp.linalg.cholesky(psi_inv)
    key, subkey = jax.random.split(key)
    Z = jax.random.normal(subkey, (nu, d))
    W = (L @ Z.T) @ (Z @ L.T)
    sigma_sample = jnp.linalg.solve(W, jnp.eye(d))
    return sigma_sample, key


def sample(
    samples: jnp.ndarray,
    measured_modes: jnp.ndarray,
    num_samples: int = 10,
    num_burn_in_samples: int = 5,
    seed: int = 1,
) -> jnp.ndarray:
    num_modes = measured_modes.shape[2] // 2
    dim = 2 * num_modes

    wishart_dof = dim
    prior_scale = jnp.eye(dim)

    sigma = jnp.eye(dim)
    num_quadrature_samples = sum(s.shape[0] for s in samples)

    key = jax.random.PRNGKey(seed)

    sigma_samples = []
    progress = tqdm(
        range(num_samples + num_burn_in_samples), desc="Sampling (Gibbs)...", leave=True
    )

    @jax.jit
    def sample_fn(sigma, key):
        # Sample latent variables from current sigma
        num_batches = measured_modes.shape[0]
        p_mu, p_sigma = latent_vars_posterior_parameters_batched(
            sigma,
            samples,
            measured_modes,
            regularization=1e-4,
        )
        key, subkey = jax.random.split(key)
        keys = jax.random.split(subkey, num_batches)
        qq = jax.vmap(jax.random.multivariate_normal)(
            keys,
            p_mu,
            p_sigma,
        )

        # Sample sigma from latent variables
        S = jnp.einsum("bnd,bne->de", qq, qq)
        psi_post = prior_scale + S
        nu_post = wishart_dof + num_quadrature_samples
        sigma, key = sample_inverse_wishart(psi_post, nu_post, key)
        return sigma, key

    for it in progress:
        sigma, key = sample_fn(sigma, key)
        if it >= num_burn_in_samples:
            sigma_samples.append(sigma)
        if it % 10 == 0:
            ll = log_likelihood(sigma, samples, measured_modes)
            progress.set_postfix(ll=ll)
    return jnp.stack(sigma_samples, axis=0)
