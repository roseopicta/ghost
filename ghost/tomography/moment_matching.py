"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Direct optimization of the coefficients of the covariance matrix
  to match per-batch empirical covariance matrices
"""

import cvxpy as cp
import jax
import jax.numpy as jnp
import numpy as np


# Old estimation function with no physicality constraint
def _estimate_unphysical(samples: jnp.array, measured_modes: jnp.array) -> jnp.array:
    d = measured_modes.shape[2]
    empirical_sigma = jnp.stack([q.T @ q / q.shape[0] for q in samples])
    A = jax.vmap(lambda p: jnp.kron(p, p))(measured_modes)
    A = A.reshape(-1, d * d)
    b = empirical_sigma.reshape(-1)
    s_vec, *_ = jnp.linalg.lstsq(A, b, rcond=None)
    sigma = s_vec.reshape(d, d)
    return sigma


def estimate(
    samples: jnp.ndarray, measured_modes: jnp.ndarray, max_iterations: int = 10_000
) -> jnp.ndarray:
    samples = np.asarray(samples, dtype=float)
    measured_modes = np.asarray(measured_modes, dtype=float)

    empirical_sigma = np.stack([q.T @ q / q.shape[0] for q in samples])
    num_modes = measured_modes.shape[2] // 2
    sigma = cp.Variable((num_modes * 2, num_modes * 2), symmetric=True)

    residuals = [
        empirical_sigma[j] - measured_modes[j] @ sigma @ measured_modes[j].T
        for j in range(len(measured_modes))
    ]

    objective = cp.Minimize(sum(cp.sum_squares(residual) for residual in residuals))

    omega = np.kron(
        np.eye(num_modes),
        np.array([[0.0, 1.0], [-1.0, 0.0]]),
    )
    physicality_constraint = cp.bmat(
        [
            [sigma, -omega],
            [omega, sigma],
        ]
    )

    problem = cp.Problem(objective, constraints=[physicality_constraint >> 0])
    problem.solve(solver=cp.SCS, eps=1e-6, max_iters=max_iterations, verbose=False)

    if problem.status not in {
        cp.OPTIMAL,
        cp.OPTIMAL_INACCURATE,
    }:
        raise RuntimeError(f"Optimization failed with error {problem.status}")

    result = np.asarray(sigma.value)
    return jnp.asarray(0.5 * (result + result.T))
