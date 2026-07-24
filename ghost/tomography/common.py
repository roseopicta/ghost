"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Common routine for the underlying probabilistic model
"""

from typing import Tuple

import jax
import jax.numpy as jnp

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


def theta_to_full_covariance_matrix(theta: jnp.ndarray, num_modes: int) -> jnp.ndarray:
    n, m = num_modes, 2 * num_modes
    omega = gaussian_utils.symplectic_form(num_modes)
    indices = jnp.triu_indices(m)

    T = jnp.zeros((m, m), dtype=jnp.float32)
    T = T.at[indices].set(theta[n:])
    T = T + T.T - jnp.diag(jnp.diag(T))

    A = omega @ T / 2
    # S = (jnp.eye(m) + A) @ jnp.linalg.inv(jnp.eye(m) - A)
    I = jnp.eye(m)
    S = jnp.linalg.solve(I - A, I + A)

    # lam = 1 + theta[:n] ** 2
    lam = 1 + jnp.exp(-5.0 + theta[:n])
    D = jnp.diag(jnp.concatenate([lam, lam]))
    return S @ D @ S.T
