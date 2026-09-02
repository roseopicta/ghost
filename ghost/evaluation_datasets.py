"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Synthetic data for evaluation
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np

from ghost import gaussian_utils


def _cov_single_mode_squeezed_state(
    squeezing_dB: float = 3, squeezing_angle: float = jnp.pi / 4
) -> jnp.ndarray:
    sigma = gaussian_utils.squeezed_vacuum(squeezing_dB, dB=True)
    R = gaussian_utils.rotation_symplectic(-squeezing_angle)
    sigma = R @ sigma @ R.T
    return sigma


def _cov_tms(squeezing_dB: float = 3) -> jnp.ndarray:
    sigma_single_mode = gaussian_utils.squeezed_vacuum(squeezing_dB, dB=True)
    sigma_two_modes = jsp.linalg.block_diag(sigma_single_mode, sigma_single_mode)
    R = jsp.linalg.block_diag(
        *[gaussian_utils.rotation_symplectic(angle) for angle in [0, np.pi / 2]]
    )
    BS = gaussian_utils.bs_symplectic(0.5)
    R_BS = BS @ R
    return R_BS @ sigma_two_modes @ R_BS.T


def _cov_linear_cluster(
    squeezing_dB: float = 3,
    T: float = (jnp.sqrt(5) - 1) / 2,
    phase_shift: float = jnp.pi / 2,
    history: int = 63,
    num_iterations: int = 200,
) -> jnp.ndarray:
    history = int(jnp.round((history + 1) / 4)) * 4 - 1

    eye = jnp.eye(2, 2)

    R = jsp.linalg.block_diag(gaussian_utils.rotation_symplectic(phase_shift), eye)
    BS = gaussian_utils.bs_symplectic(T)
    BS_R = BS @ R

    symplectic = jsp.linalg.block_diag(*([eye] * history + [BS_R]))

    sigma = jsp.linalg.block_diag(*([gaussian_utils.vacuum()] * (history + 2)))
    sqz = gaussian_utils.squeezed_vacuum(squeezing_dB, dB=True)
    for i in range(num_iterations):
        sigma = jsp.linalg.block_diag(sigma[2:, 2:], sqz)
        sigma = symplectic @ sigma @ symplectic.T
    sigma = sigma[:-2, :-2]
    return sigma


def _cov_graph_state(G: jnp.ndarray, squeezing_dB: float = 3) -> jnp.ndarray:
    sqz = gaussian_utils.squeezed_vacuum(-squeezing_dB, dB=True)
    num_modes = G.shape[0]
    d = jsp.linalg.block_diag(*([sqz] * num_modes))
    I = jnp.eye(num_modes, num_modes)
    X = jsp.linalg.inv(jsp.linalg.sqrtm(I + G @ G)).real
    Y = G @ X
    S = jnp.block([[X, -Y], [Y, X]])
    S = gaussian_utils.xxpp_to_xpxp(S)
    return S @ d @ S.T


def _cov_GHZ(num_modes: int = 6, squeezing_dB: float = 3) -> jnp.ndarray:
    G = jnp.array(
        [
            [1 if i == 0 or j == 0 else 0 for j in range(num_modes)]
            for i in range(num_modes)
        ]
    )
    angles = jnp.array([-np.pi / 2 if i == 0 else 0.0 for i in range(num_modes)])
    angles += np.pi / 2
    sigma = _cov_graph_state(G, squeezing_dB)
    S = jsp.linalg.block_diag(
        *[gaussian_utils.rotation_symplectic(angle) for angle in angles]
    )
    return S @ sigma @ S.T


def apply_losses(sigma: jnp.ndarray, eta: float = 1.0) -> jnp.ndarray:
    return sigma * eta + (1 - eta) * jnp.eye(sigma.shape[0])


@dataclass
class TomographyDataset:
    num_modes: int
    sigma: jnp.array
    measured_modes: jnp.array
    samples: jnp.array


def single_mode_dataset(
    num_phase_values: int = 50, num_samples: int = 1000, seed: int = 0, eta: float = 1.0
) -> TomographyDataset:
    sigma = apply_losses(_cov_single_mode_squeezed_state(), eta)
    phases = jnp.linspace(0, jnp.pi, num_phase_values, endpoint=False)
    measured_modes = gaussian_utils.homodyne_phase_to_measured_modes(phases, 1)
    samples = gaussian_utils.generate_homodyne_samples(
        sigma, measured_modes, num_samples=num_samples, seed=seed
    )
    return TomographyDataset(
        num_modes=1, sigma=sigma, measured_modes=measured_modes, samples=samples
    )


def tms_dataset(
    num_phase_values: int = 50, num_samples: int = 1000, seed: int = 0, eta: float = 1.0
) -> TomographyDataset:
    sigma = apply_losses(_cov_tms(), eta)
    def _triangle(t: np.ndarray, frequency: float) -> np.ndarray:
        ramp, _ = np.modf(t * frequency)
        triangle = np.minimum(2 * ramp, 2 - 2 * ramp)
        return triangle

    t = np.arange(num_phase_values) / num_phase_values
    phases = np.zeros((num_phase_values, 2))
    phases[:, 0] = np.pi * _triangle(t, 10)
    phases[:, 1] = np.pi * _triangle(t, 10 * np.sqrt(3))

    measured_modes = gaussian_utils.homodyne_phase_to_measured_modes(phases, 2)
    samples = gaussian_utils.generate_homodyne_samples(
        sigma, measured_modes, num_samples=num_samples, seed=seed
    )
    return TomographyDataset(
        num_modes=2, sigma=sigma, measured_modes=measured_modes, samples=samples
    )


def linear_cluster_dataset(
    num_phase_values: int = 50,
    num_samples: int = 1_000,
    seed: int = 1000,
    window_size: int = 7,
    eta: float = 0.9,
) -> TomographyDataset:
    sigma = apply_losses(_cov_linear_cluster(), eta)
    phases = jnp.linspace(0, jnp.pi, num_phase_values, endpoint=False)
    measured_modes = gaussian_utils.homodyne_phase_to_measured_modes(
        phases, sigma.shape[0] // 2
    )
    samples = gaussian_utils.generate_homodyne_samples(
        sigma,
        measured_modes,
        num_samples=num_samples,
        seed=seed,
        window_size=window_size,
    )
    return TomographyDataset(
        num_modes=window_size,
        sigma=sigma[: window_size * 2, : window_size * 2],
        measured_modes=gaussian_utils.homodyne_phase_to_measured_modes(
            phases, window_size
        ),
        samples=samples,
    )


def get_random_measured_modes(num_modes: int, num_random_modes: int, seed: int):
    key = jax.random.key(seed=seed)
    key, subkey = jax.random.split(key)
    amplitudes = jax.random.bernoulli(
        subkey, p=0.5, shape=(num_random_modes, num_modes)
    ).astype(jnp.float32)
    row_sums = amplitudes.sum(axis=1)
    force_idx = jax.random.randint(subkey, (num_random_modes,), 0, num_modes)
    amplitudes = amplitudes.at[jnp.arange(num_random_modes), force_idx].set(
        jnp.where(
            row_sums == 0, 1.0, amplitudes[jnp.arange(num_random_modes), force_idx]
        )
    )
    norms = (jnp.abs(amplitudes) ** 2).sum(axis=1, keepdims=True)
    amplitudes = amplitudes / jnp.sqrt(norms)
    phases = jax.random.uniform(subkey, shape=(num_random_modes, num_modes))
    measured_modes = amplitudes * jnp.exp(1j * phases * np.pi)
    measured_modes = jnp.hstack([measured_modes.real, measured_modes.imag])
    measured_modes = measured_modes[:, None, :]
    return measured_modes


def graph_state_dataset(
    connectivity: int,
    num_samples: int = 1_000,
    seed: int = 1000,
    eta: float = 1.0,
    squeezing_dB: float = 3,
    num_modes: int = 6,
    joint_homodyne: bool = True,
    num_random_measurements: int = 0,
) -> TomographyDataset:
    if connectivity < 2:
        sigma = _cov_GHZ(num_modes, squeezing_dB=squeezing_dB)
    else:
        neighbors = np.zeros((num_modes,))
        neighbors[1] = 1
        neighbors[-1] = 1
        if connectivity == 3:
            neighbors[num_modes // 2] = 1
        elif connectivity == 4:
            neighbors[2] = 1
            neighbors[-2] = 1
        elif connectivity == num_modes - 1:
            neighbors[1:-1] = 1
        elif connectivity != 2:
            raise ValueError("Unsupported connectivity value")
        G = jsp.linalg.toeplitz(jnp.array(neighbors))
        sigma = _cov_graph_state(G, squeezing_dB=squeezing_dB)

    sigma = apply_losses(sigma, eta)

    if joint_homodyne:
        if num_random_measurements:
            raise NotImplementedError(
                "Random measurement basis not implemented for joint-homodyne!"
            )
        phases = []

        num_code_rows = int(np.floor(np.log2(num_modes))) + 1
        labels = np.arange(1, num_modes + 1, dtype=np.int64)
        powers = 2 ** np.arange(num_code_rows, dtype=np.int64)
        binary_patterns = (labels[None, :] // powers[:, None]) % 2
        phases = np.vstack(
            [
                np.zeros((1, num_modes)),
                binary_patterns * (np.pi / 2),
                np.full((1, num_modes), np.pi / 4),
            ]
        )
        phases = jnp.asarray(phases)
        measured_modes = gaussian_utils.homodyne_phase_to_measured_modes(
            phases, num_modes
        )
    else:
        if num_random_measurements:
            measured_modes = get_random_measured_modes(
                num_modes, num_random_measurements, seed
            )
        else:
            measured_modes = []
            for i in range(num_modes * 2):
                for j in range(i, num_modes * 2):
                    p = jnp.zeros((2 * num_modes, 1))
                    coefficient = 1.0 if i == j else 1 / jnp.sqrt(2)
                    p = p.at[i].set(coefficient).at[j].set(coefficient)
                    measured_modes.append(p.T)
            measured_modes = jnp.array(measured_modes)

    samples = gaussian_utils.generate_homodyne_samples(
        sigma, measured_modes, num_samples=num_samples, seed=seed
    )
    return TomographyDataset(
        num_modes=num_modes, sigma=sigma, measured_modes=measured_modes, samples=samples
    )
