"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Utilities for manipulating Gaussian states
"""

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from ghost import plot_colors

# All computations follow the conventions from https://arxiv.org/abs/2102.05748
# Covariance matrices are represented in xpxp convention.


def squeezed_vacuum(s: float, dB: bool = False) -> jnp.ndarray:
    if dB:
        s = 10 ** (-s / 10.0)
    return jnp.diag(jnp.array([s, 1 / s]))


def vacuum() -> jnp.ndarray:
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
    return jnp.acos(jnp.sqrt(t))


def rotation_symplectic(theta: float) -> jnp.ndarray:
    return jnp.array(
        [[jnp.cos(theta), jnp.sin(theta)], [-jnp.sin(theta), jnp.cos(theta)]]
    )


def bs_symplectic(t: float) -> jnp.ndarray:
    return jnp.kron(rotation_symplectic(T_to_angle(t)), jnp.eye(2, 2))


def symplectic_form(num_modes: int) -> jnp.ndarray:
    omega = jnp.array([[0.0, 1.0], [-1.0, 0.0]])
    return jnp.kron(jnp.eye(num_modes), omega)


def smallest_symplectic_eval(sigma: jnp.ndarray) -> float:
    n = sigma.shape[0] // 2
    omega = symplectic_form(n)
    ev = jnp.linalg.eigvals(1j * omega @ sigma)
    return jnp.min(jnp.abs(ev))


def is_physical_cov(sigma: jnp.ndarray, tol=1e-4) -> bool:
    return smallest_symplectic_eval(sigma) >= (1.0 - tol)


def add_noise_until_physical(sigma: jnp.ndarray) -> jnp.ndarray:
    n = sigma.shape[0] // 2
    omega = symplectic_form(n)
    sigma = 0.5 * (sigma + sigma.T)
    min_eigenvalue = jnp.linalg.eigvalsh(sigma + 1j * omega)[0]
    noise = jnp.maximum(0.0, -min_eigenvalue)
    return sigma + noise * jnp.eye(sigma.shape[0], dtype=sigma.dtype)


def clip_symplectic_eigenvalues(sigma: jnp.ndarray, threshold=1e-8) -> jnp.ndarray:
    dim = sigma.shape[0] // 2

    evals, evecs = jnp.linalg.eigh(sigma)
    evals = jnp.maximum(evals, 1e-8)
    sqrt_evals = jnp.sqrt(evals)
    inv_sqrt_evals = 1.0 / sqrt_evals

    sigma_inv_half = (evecs * inv_sqrt_evals) @ evecs.T
    sigma_half = (evecs * sqrt_evals) @ evecs.T
    Omega = symplectic_form(dim)

    # \Psi quantity from https://arxiv.org/pdf/2403.04596 Box 5
    Psi = sigma_inv_half @ Omega @ sigma_inv_half

    # We can bypass the schur decomposition and reordering
    # performed in Williamson decomposition (see for example:
    # https://github.com/XanaduAI/thewalrus/blob/master/thewalrus/decompositions.py#L85
    # by diagonalising -\Psi^2, which is real and hermitian.
    # The egeinvalues of -\Psi^2 are 1/\nu^2 where \nu are the
    # elements of the diagonal D in the Williamson decomposition
    # of \Sigma = SDS^T
    H = -Psi @ Psi
    inv_nu_squared, O = jnp.linalg.eigh(H)

    # We find the factor to scale up the \nu below 1
    nu_fix = jnp.maximum(1.0, jnp.sqrt(inv_nu_squared))

    # We apply this correction directly in the "noise space".
    sigma = sigma_half @ (O * nu_fix) @ O.T @ sigma_half

    # Enforce symmetry too
    return 0.5 * (sigma + sigma.T)


def fidelity(sigma_1: jnp.ndarray, sigma_2: jnp.ndarray) -> float:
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
    F = jnp.exp(a - 0.5 * b)
    return float(F.real)


def plot_covariance_matrix(
    sigma: jnp.ndarray,
    title: Optional[str] = None,
    show_var_names: bool = False,
    sequential: bool = False,
    axs: Optional[plt.Axes] = None,
    switch_xp_convention: bool = False,
    subtract_identity: bool = False,
    scale: Optional[float] = None,
    cmap=plot_colors.DIVERGING_COLORMAP_BLUE_PINK,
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
    max_v = jnp.max(sigma) if scale is None else scale
    pcm = axs.imshow(sigma, cmap=cmap, vmin=-max_v, vmax=max_v)
    plt.colorbar(pcm, ax=axs, fraction=0.046, pad=0.04)

    if title:
        axs.set_title(title)

    if show_var_names:
        start = n // 4
        if sequential:
            indice = lambda x: f"k{(x - start):+}" if (x - start) else "k"
        else:
            indice = lambda x: str(x)

        if switch_xp_convention:
            var_names = [
                [f"$\\hat{{x}}_{{{indice(i)}}}$" for i in range(n // 2)],
                [f"$\\hat{{p}}_{{{indice(i)}}}$" for i in range(n // 2)],
            ]
        else:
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


def homodyne_phase_to_measured_modes(
    phases: jnp.ndarray, num_modes: int = -1
) -> jnp.ndarray:
    num_angles = phases.shape[0]

    if phases.ndim == 1:
        phases = jnp.broadcast_to(phases[:, None], (num_angles, num_modes))
    else:
        num_modes = phases.shape[1]

    basis = jnp.eye(num_modes)  # (M, M)

    cos_part = basis[None] * jnp.cos(phases)[:, :, None]
    sin_part = basis[None] * jnp.sin(phases)[:, :, None]

    return jnp.stack([cos_part, sin_part], axis=-1).reshape(
        num_angles, num_modes, 2 * num_modes
    )


def generate_homodyne_samples(
    sigma: jnp.ndarray,
    measured_modes: jnp.ndarray,
    num_samples: int = 1000,
    seed: int = 0,
    window_size: int = 1,
) -> jnp.ndarray:
    all_samples = []
    key = jax.random.PRNGKey(seed)
    for p in measured_modes:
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
