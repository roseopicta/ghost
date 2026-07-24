"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Direct optimization of the coefficients of the covariance matrix
  to match per-batch empirical covariance matrices
"""

import jax
import jax.numpy as jnp


def estimate(samples: jnp.array, measured_modes: jnp.array) -> jnp.array:
    d = measured_modes.shape[2]
    empirical_projected_sigma = jnp.stack([q.T @ q / q.shape[0] for q in samples])
    A = jax.vmap(lambda p: jnp.kron(p, p))(measured_modes)
    A = A.reshape(-1, d * d)
    b = empirical_projected_sigma.reshape(-1)
    s_vec, *_ = jnp.linalg.lstsq(A, b, rcond=None)
    sigma = s_vec.reshape(d, d)
    return sigma
