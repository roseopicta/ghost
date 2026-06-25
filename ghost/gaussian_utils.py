"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Utilities for manipulating gaussian states
"""

from typing import Callable, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rc

rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
rc("text", usetex=True)


# All computations follow the conventions from https://arxiv.org/abs/2102.05748
# Covariance matrices are represented in xpxp convention.


def squeezed_vacuum(s: float, dB: bool = False) -> jnp.ndarray:
    """
    Compute the covariance matrix of a squeezed vacuum state.

    Args:
        s: Squeezing parameter.
        dB: whether the parameter is expressed in dB.

    Returns:
        2x2 covariance matrix.
    """
    if dB:
        s = 10 ** (-s / 10.0)
    return jnp.diag(jnp.array([s, 1 / s]))


def vacuum() -> jnp.ndarray:
    """
    Return the covariance matrix of a vacuum state.

    Returns:
        2x2 identity matrix as a NumPy array.
    """
    return jnp.eye(2, 2)


def xpxp_to_xxpp(matrix: jnp.ndarray) -> jnp.ndarray:
    n = matrix.shape[0]
    ix = jnp.concatenate([jnp.arange(0, n, 2), jnp.arange(1, n, 2)])
    return matrix[jnp.ix_(ix, ix)]


def xxpp_to_xpxp(matrix: jnp.ndarray) -> jnp.ndarray:
    n = matrix.shape[0]
    ix = (jnp.arange(n) // 2) + (jnp.arange(n) % 2) * (n // 2)
    return matrix[jnp.ix_(ix, ix)]


def T_to_angle(t: float) -> float:
    """
    Convert transmittance to beam-splitter angle.

    Args:
        t: Transmittance (0 ≤ t ≤ 1).

    Returns:
        Corresponding angle in radians.
    """
    return jnp.acos(jnp.sqrt(t))


def rotation_symplectic(theta: float) -> jnp.ndarray:
    """
    Generate the 2x2 symplectic rotation matrix.

    Args:
        theta: Rotation angle in radians.

    Returns:
        2x2 symplectic matrix.
    """
    return jnp.array(
        [[jnp.cos(theta), jnp.sin(theta)], [-jnp.sin(theta), jnp.cos(theta)]]
    )


def bs_symplectic(t: float) -> jnp.ndarray:
    """
    Generate the 4x4 symplectic matrix of a beam-splitter.

    Args:
        t: Transmittance (0 ≤ t ≤ 1).

    Returns:
        4x4 symplectic matrix.
    """
    return jnp.kron(rotation_symplectic(T_to_angle(t)), jnp.eye(2, 2))


def symplectic_form(n):
    omega = jnp.array([[0.0, 1.0], [-1.0, 0.0]])
    return jnp.kron(jnp.eye(n), omega)


def smallest_symplectic_eval(sigma):
    n = sigma.shape[0] // 2
    Omega = symplectic_form(n)
    ev = jnp.linalg.eigvals(1j * Omega @ sigma)
    return jnp.min(jnp.abs(ev))


def is_physical_cov(sigma, tol=1e-4):
    return smallest_symplectic_eval(sigma) >= (1.0 - tol)


def make_physical(sigma, threshold=1e-8):
    dim = sigma.shape[0] // 2

    evals, evecs = jnp.linalg.eigh(sigma)
    evals = jnp.maximum(evals, 1e-8)
    sqrt_evals = jnp.sqrt(evals)
    inv_sqrt_evals = 1.0 / sqrt_evals

    C_half = (evecs * sqrt_evals) @ evecs.T
    C_inv_half = (evecs * inv_sqrt_evals) @ evecs.T
    Omega = symplectic_form(dim)

    A = C_inv_half @ Omega @ C_inv_half
    H = A.T @ A
    lambda_H, U = jnp.linalg.eigh(H)
    lambda_H_sqrt = jnp.maximum(1.0, jnp.sqrt(lambda_H))

    Phi = (U * lambda_H_sqrt) @ U.T
    sigma = C_half @ Phi @ C_half

    # Enforce symmetry too
    return 0.5 * (sigma + sigma.T)


def fidelity(sigma_1, sigma_2):
    d = sigma_1.shape[0] // 2
    Id = jnp.identity(2 * d)
    Omega = symplectic_form(d)
    sigma_mean = 0.5 * (sigma_1 + sigma_2)

    X = Id - sigma_2 @ Omega @ sigma_1 @ Omega
    Y = jnp.linalg.solve(sigma_mean, X)
    W = -0.5j * (Omega.T @ Y)
    eigvals = np.linalg.eigvals(W)
    eigvals = eigvals[eigvals >= 0]
    a = jnp.sum(jnp.arccosh(eigvals))
    _, b = jnp.linalg.slogdet(sigma_mean)
    F = jnp.exp(a - 0.5 * b).real

    return F


def plot_covariance_matrix(
    sigma: jnp.ndarray,
    title: Optional[str] = None,
    show_var_names: bool = False,
    sequential: bool = False,
    axs: Optional[plt.Axes] = None,
    switch_xp_convention: bool = False,
    subtract_identity: bool = False,
):
    """
    Plot a covariance matrix as a heatmap.

    Args:
        sigma: Covariance matrix to plot.
        title: Optional title for the plot.
        show_var_names: Whether to label x and y axes with variable names.
        sequential: Whether to label modes sequentially (e.g., x1, p1, x2, p2, ...).
        axs: Optional matplotlib Axes object to draw on. Creates a new figure if None.
    """
    if axs is None:
        plt.figure(figsize=(4, 4))
        axs = plt.gca()

    if switch_xp_convention:
        sigma = xpxp_to_xxpp(sigma)
    if subtract_identity:
        sigma = sigma - jnp.eye(*sigma.shape)
    n, _ = sigma.shape
    max_v = jnp.max(sigma)
    pcm = axs.imshow(sigma, cmap="seismic", vmin=-max_v, vmax=max_v)
    plt.colorbar(pcm, ax=axs, fraction=0.046, pad=0.04)

    if title:
        axs.set_title(title)

    if show_var_names:
        start = n // 4
        if sequential:
            indice = lambda x: f"k{(x - start):+}" if (x - start) else "k"
        else:
            indice = lambda x: str(x)

        var_names = [
            [f"$\\hat{{x}}_{{{indice(i)}}}$", f"$\\hat{{p}}_{{{indice(i)}}}$"]
            for i in range(n // 2)
        ]
        var_names = sum(var_names, [])
        axs.set_xticks(range(n), var_names)
        axs.set_yticks(range(n), var_names)
    else:
        axs.set_xticks([])
        axs.set_yticks([])


def _generate_homodyne_samples_parallel(
    projected_sigma: jnp.ndarray, num_samples: int, key: jax.Array
) -> Tuple[jnp.ndarray, jax.Array]:
    num_modes = projected_sigma.shape[0]
    key, subkey = jax.random.split(key)
    return jax.random.multivariate_normal(
        subkey, jnp.zeros(num_modes), projected_sigma, shape=(num_samples,)
    ), key


def _generate_homodyne_samples_sequential(
    sigma: jnp.ndarray, num_samples: int, key: jax.Array
) -> Tuple[jnp.ndarray, jax.Array]:
    K = sigma.shape[0]
    if K % 8 != 0:
        raise ValueError("The size of the covariance matrix must be a multiple of 8")
    step = K // 8
    half = K // 2
    sigma_11 = sigma[:half, :half]
    sigma_12 = sigma[:half, half:]
    sigma_21 = sigma[half:, :half]
    sigma_22 = sigma[half:, half:]
    inv_sigma_11 = jnp.linalg.inv(sigma_11)

    # Generate the first K / 2 samples directly
    l = jnp.linalg.cholesky(sigma)
    key, subkey = jax.random.split(key)
    block = l @ jax.random.normal(subkey, shape=(K,))

    cov_cond = sigma_22 - sigma_21 @ inv_sigma_11 @ sigma_12
    l_cond = jnp.linalg.cholesky(cov_cond)

    key, subkey = jax.random.split(key)
    num_steps = num_samples // step - 1
    random_n = jax.random.normal(subkey, shape=(num_steps, half))

    x_chunks = [block[:half]]
    context = block[:half]

    for i in range(num_steps):
        # Parameters of conditional distribution
        mu_cond = sigma_21 @ jnp.linalg.solve(sigma_11, context)
        next_half = l_cond @ random_n[i] + mu_cond
        x_chunks.append(next_half[:step])
        context = jnp.concatenate([context[step:], next_half[:step]])
    x = jnp.concatenate(x_chunks)
    x = x[:num_samples]
    return x, key


def get_homodyne_projectors(angles: jnp.ndarray, num_modes: int = -1) -> jnp.ndarray:
    num_angles = angles.shape[0]

    if angles.ndim == 1:
        angles = jnp.broadcast_to(angles[:, None], (num_angles, num_modes))
    else:
        num_modes = angles.shape[1]

    basis = jnp.eye(num_modes)  # (M, M)

    cos_part = basis[None] * jnp.cos(angles)[:, :, None]
    sin_part = basis[None] * jnp.sin(angles)[:, :, None]

    return jnp.stack([cos_part, sin_part], axis=-1).reshape(
        num_angles, num_modes, 2 * num_modes
    )


def generate_homodyne_samples(
    sigma: jnp.ndarray,
    projectors: jnp.ndarray,
    num_samples: int = 1000,
    seed: int = 0,
    window_size: int = 1,
) -> jnp.ndarray:
    all_samples = []
    key = jax.random.PRNGKey(seed)
    for p in projectors:
        projected_sigma = p @ sigma @ p.T
        if window_size == 1:
            samples, key = _generate_homodyne_samples_parallel(
                projected_sigma, num_samples, key
            )
        else:
            sequential_samples, key = _generate_homodyne_samples_sequential(
                projected_sigma, num_samples, key
            )
            samples = jnp.array(
                np.lib.stride_tricks.sliding_window_view(
                    sequential_samples, window_shape=window_size
                )
            )
        all_samples.append(samples)
    return jnp.stack(all_samples)
