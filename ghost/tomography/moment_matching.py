"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Direct optimization of the coefficients of the covariance matrix
  to match per-batch empirical covariance matrices
"""

from typing import Optional

import cvxpy as cp
import jax
import jax.numpy as jnp
import numpy as np

from ghost.tomography.common import empirical_covariances


# Old estimation function with no physicality constraint
def _estimate_unphysical(samples: jnp.array, measured_modes: jnp.array) -> jnp.array:
    d = measured_modes.shape[2]
    empirical_sigma = empirical_covariances(samples)
    A = jax.vmap(lambda p: jnp.kron(p, p))(measured_modes)
    A = A.reshape(-1, d * d)
    b = empirical_sigma.reshape(-1)
    s_vec, *_ = jnp.linalg.lstsq(A, b, rcond=None)
    sigma = s_vec.reshape(d, d)
    return sigma


def estimate(
    samples: jnp.ndarray,
    measured_modes: jnp.ndarray,
    max_sdp_iterations: int = 10_000,
    num_reweighting_iterations: int = 0,
) -> jnp.ndarray:
    samples = np.asarray(samples, dtype=float)
    measured_modes = np.asarray(measured_modes, dtype=float)

    empirical_sigma = np.stack([q.T @ q / q.shape[0] for q in samples])
    sample_counts = np.asarray(
        [q.shape[0] for q in samples],
        dtype=float,
    )

    num_modes = measured_modes.shape[2] // 2
    dim = 2 * num_modes

    omega = np.kron(
        np.eye(num_modes),
        np.array([[0.0, 1.0], [-1.0, 0.0]]),
    )

    def solve(
        w: Optional[list[np.ndarray]] = None,
        initial_sigma: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        sigma = cp.Variable((dim, dim), symmetric=True)

        residuals = [
            empirical_sigma[j] - measured_modes[j] @ sigma @ measured_modes[j].T
            for j in range(len(measured_modes))
        ]

        if w is None:
            objective_terms = [cp.sum_squares(residual) for residual in residuals]
        else:
            objective_terms = [
                0.5
                * sample_counts[j]
                * cp.sum_squares(w[j] @ residuals[j] @ w[j].T)
                for j in range(len(measured_modes))
            ]

        physicality_constraint = cp.bmat(
            [
                [sigma, -omega],
                [omega, sigma],
            ]
        )

        problem = cp.Problem(
            cp.Minimize(sum(objective_terms)),
            constraints=[physicality_constraint >> 0],
        )

        if initial_sigma is not None:
            sigma.value = initial_sigma

        problem.solve(
            solver=cp.SCS,
            eps=1e-6,
            max_iters=max_sdp_iterations,
            warm_start=initial_sigma is not None,
            verbose=False,
        )

        if problem.status not in {
            cp.OPTIMAL,
            cp.OPTIMAL_INACCURATE,
        }:
            raise RuntimeError(f"Optimization failed with error code {problem.status}")

        result = np.asarray(sigma.value)
        return 0.5 * (result + result.T)

    sigma = solve()
    for _ in range(num_reweighting_iterations):
        w = []
        for mm in measured_modes:
            m_sigma = mm @ sigma @ mm.T
            m_sigma = 0.5 * (m_sigma + m_sigma.T)

            eigenvalues, eigenvectors = np.linalg.eigh(m_sigma)
            eigenvalue_floor = 1e-10 * max(1.0, float(np.max(eigenvalues)))
            eigenvalues = np.maximum(eigenvalues, eigenvalue_floor)

            inverse_sqrt = eigenvectors @ np.diag(eigenvalues**-0.5) @ eigenvectors.T
            w.append(inverse_sqrt)

        sigma = solve(w=w, initial_sigma=sigma)
    return jnp.asarray(sigma)
