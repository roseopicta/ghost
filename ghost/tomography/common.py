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


def posterior_gain_and_covariance(
    sigma: jnp.ndarray, p: jnp.ndarray, regularization: float = 0.0
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    A = p @ sigma @ jnp.swapaxes(p, -1, -2)
    B = p @ sigma.T
    X = jnp.linalg.solve(A, B)
    sigma_p_r = jnp.swapaxes(X, -1, -2)
    sigma_post = sigma - sigma_p_r @ p @ sigma
    sigma_post += regularization * jnp.eye(sigma.shape[0])[None]
    return sigma_p_r, sigma_post


def latent_vars_posterior_parameters_batched(
    sigma: jnp.ndarray,
    q: jnp.ndarray,
    p: jnp.ndarray,
    regularization: float = 0.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    sigma_p_r, sigma_post = posterior_gain_and_covariance(sigma, p, regularization)
    mu = q @ jnp.swapaxes(sigma_p_r, -1, -2)
    return mu, sigma_post


def empirical_covariances(samples: jnp.ndarray) -> jnp.ndarray:
    return jnp.einsum("bni,bnj->bij", samples, samples) / max(samples.shape[1], 1)


def latent_vars_posterior_second_moments(
    sigma: jnp.ndarray,
    covariances: jnp.ndarray,
    p: jnp.ndarray,
    regularization: float = 0.0,
) -> jnp.ndarray:
    sigma_p_r, sigma_post = posterior_gain_and_covariance(sigma, p, regularization)
    return sigma_post + sigma_p_r @ covariances @ jnp.swapaxes(sigma_p_r, -1, -2)


def log_likelihood_from_covariances(
    sigma: jnp.ndarray,
    covariances: jnp.ndarray,
    measured_modes: jnp.ndarray,
    num_samples: int,
) -> float:
    cov = measured_modes @ sigma @ jnp.swapaxes(measured_modes, -1, -2)
    _, logdet = jnp.linalg.slogdet(cov)
    mahalanobis = jnp.trace(jnp.linalg.solve(cov, covariances), axis1=-2, axis2=-1)
    d = cov.shape[-1]
    return -0.5 * num_samples * jnp.sum(mahalanobis + logdet + d * jnp.log(2 * jnp.pi))


def measured_spectra(
    sigma: jnp.ndarray, measured_modes: jnp.ndarray, min_radius: float = 1e-12
) -> jnp.ndarray:
    cov = measured_modes @ sigma @ jnp.swapaxes(measured_modes, -1, -2)
    mean = 0.5 * (cov[:, 0, 0] + cov[:, 1, 1])
    diff = 0.5 * (cov[:, 0, 0] - cov[:, 1, 1])
    radius = jnp.sqrt(diff**2 + cov[:, 0, 1] ** 2 + min_radius)
    return jnp.stack((mean - radius, mean + radius), axis=1)


def log_likelihood_from_samples(
    sigma: jnp.ndarray, samples: jnp.ndarray, measured_modes: jnp.ndarray
) -> float:
    return log_likelihood_from_covariances(
        sigma, empirical_covariances(samples), measured_modes, samples.shape[1]
    )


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
