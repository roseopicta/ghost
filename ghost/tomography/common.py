"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Common routine for the underlying probabilistic model
"""

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import jax.scipy as jsp

from ghost import gaussian_utils


def latent_vars_posterior_parameters(
    sigma: jnp.ndarray, q: jnp.ndarray, p: jnp.ndarray, regularization: float = 0.0
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    sigma_p_r = jnp.linalg.solve(p @ sigma @ p.T, p @ sigma.T).T
    mu = q @ sigma_p_r.T
    sigma_post = sigma - sigma_p_r @ p @ sigma
    sigma_post += regularization * jnp.eye(sigma.shape[0])
    return mu, sigma_post


def latent_vars_posterior_parameters_batched(
    sigma: jnp.ndarray,
    q: jnp.ndarray,
    p: jnp.ndarray,
    regularization: float = 0.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    A = p @ sigma @ jnp.swapaxes(p, -1, -2)
    B = p @ sigma.T
    X = jnp.linalg.solve(A, B)
    sigma_p_r = jnp.swapaxes(X, -1, -2)
    mu = q @ jnp.swapaxes(sigma_p_r, -1, -2)
    sigma_post = sigma - sigma_p_r @ p @ sigma
    sigma_post += regularization * jnp.eye(sigma.shape[0])[None]
    return mu, sigma_post


def batch_log_likelihood(
    sigma: jnp.ndarray, samples: jnp.ndarray, projector: jnp.ndarray
) -> float:
    cov = projector @ sigma @ projector.T

    _, logdet = jnp.linalg.slogdet(cov)
    mahalanobis = jnp.sum(samples * jnp.linalg.solve(cov, samples.T).T)
    n = samples.shape[0]
    d = cov.shape[0]
    return -0.5 * (mahalanobis + n * logdet + n * d * jnp.log(2 * jnp.pi))


def log_likelihood(
    sigma: jnp.ndarray, samples: jnp.ndarray, measured_modes: jnp.ndarray
) -> float:
    ll = jax.vmap(batch_log_likelihood, in_axes=(None, 0, 0))
    return jnp.sum(ll(sigma, samples, measured_modes))


def prepare_holdout_set(
    samples: jnp.ndarray,
    fraction: float,
    key: Optional[jax.Array] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    num_samples_per_setting = samples.shape[1]
    num_holdout = round(fraction * num_samples_per_setting)
    if num_holdout >= num_samples_per_setting or num_holdout < 0:
        raise ValueError("Invalid cross-validation split")

    if key is None:
        key = jax.random.PRNGKey(0)

    permutation = jax.random.permutation(key, num_samples_per_setting)

    holdout_indices = permutation[:num_holdout]
    training_indices = permutation[num_holdout:]

    training_samples = samples[:, training_indices, ...]
    holdout_samples = samples[:, holdout_indices, ...]

    return training_samples, holdout_samples


def get_sigma_points(s: jnp.ndarray) -> jnp.ndarray:
    S = jnp.einsum("bni,bnj->bij", s, s) * s.shape[2] / max(s.shape[1], 1)
    w, v = jnp.linalg.eigh(S)
    return jnp.sqrt(jnp.maximum(w, 0))[:, :, None] * jnp.swapaxes(v, 1, 2)
