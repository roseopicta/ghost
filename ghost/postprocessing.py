"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Post-hoc choice of the phase reference of a covariance matrix

A convention maps a covariance matrix to (cost, tie_break_criterion).
An optimization routine finds the phase that minimizes the cost; and the tie break
criterion is used to decide whether to swap x and p, when the two permutations
have the same cost.
"""

from typing import Callable, Optional, Tuple

import jax
import jax.numpy as jnp
from scipy.optimize import minimize_scalar

from ghost import gaussian_utils

PhaseConvention = Callable[[jnp.ndarray], Tuple[float, float]]


def first_mode_squeezed_in_x_convention(sigma: jnp.ndarray) -> Tuple[float, float]:
    return jnp.abs(sigma[0, 1]), sigma[0, 0] - sigma[1, 1]


def uncorrelated_xp_convention(
    sigma: jnp.ndarray, num_modes: Optional[int] = None
) -> Tuple[float, float]:
    if num_modes is not None:
        sigma = sigma[: 2 * num_modes, : 2 * num_modes]
    variances = jnp.diag(sigma)
    return (
        jnp.sum(sigma[1::2, 0::2] ** 2),
        jnp.sum(variances[0::2]) - jnp.sum(variances[1::2]),
    )


def rotate(matrix: jnp.ndarray, phase: float) -> jnp.ndarray:
    r = jnp.kron(
        jnp.eye(matrix.shape[0] // 2), gaussian_utils.rotation_symplectic(phase)
    )
    return r @ matrix @ r.T


def optimize_phase(
    sigma: jnp.ndarray, convention: PhaseConvention, num_points: int = 180
) -> float:
    criteria = lambda phase: convention(rotate(sigma, phase))
    phases = jnp.linspace(0, jnp.pi, num_points, endpoint=False)
    costs = jax.vmap(criteria)(phases)[0]
    start, step = float(phases[jnp.argmin(costs)]), jnp.pi / num_points
    phase = minimize_scalar(
        lambda phase: float(criteria(phase)[0]),
        bounds=(start - step, start + step),
        method="bounded",
        options={"xatol": 1e-6},
    ).x

    cost, tie_break = criteria(phase)
    xp_swapped_cost, xp_swapped_tie_break = criteria(phase + jnp.pi / 2)

    tie = xp_swapped_cost - cost <= 1e-4 * (jnp.max(costs) - cost)
    swap = bool(tie and xp_swapped_tie_break < tie_break)
    return (phase + swap * jnp.pi / 2) % jnp.pi


def align_phase(sigma: jnp.ndarray, convention: PhaseConvention) -> jnp.ndarray:
    return rotate(sigma, optimize_phase(sigma, convention))


def symmetrize_xp(sigma: jnp.ndarray) -> jnp.ndarray:
    xp = (sigma[0::2, 1::2] + sigma[1::2, 0::2]) / 2
    return sigma.at[0::2, 1::2].set(xp).at[1::2, 0::2].set(xp)
