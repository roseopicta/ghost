# MIT License
#
# Copyright (c) 2026 Émilie Gillet [emilie.gillet@lkb.upmc.fr]
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from dataclasses import dataclass

import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np

from ghost import gaussian_utils


def _cov_single_mode_squeezed_state(
    squeezing_dB: float = 3, squeezing_angle: float = jnp.pi / 4
) -> jnp.ndarray:
    s = 10 ** (-squeezing_dB / 10)
    sigma = gaussian_utils.squeezed_vacuum(s)
    R = gaussian_utils.rotation_symplectic(-squeezing_angle)
    sigma = R @ sigma @ R.T
    return sigma


def _cov_tms(squeezing_dB: float = 3) -> jnp.ndarray:
    s = 10 ** (-squeezing_dB / 10)
    sigma_single_mode = gaussian_utils.squeezed_vacuum(s)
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

    s = 10 ** (-squeezing_dB / 10)
    eye = jnp.eye(2, 2)

    R = jsp.linalg.block_diag(gaussian_utils.rotation_symplectic(phase_shift), eye)
    BS = gaussian_utils.bs_symplectic(T)
    BS_R = BS @ R

    symplectic = jsp.linalg.block_diag(*([eye] * history + [BS_R]))

    sigma = jsp.linalg.block_diag(*([gaussian_utils.vacuum()] * (history + 2)))
    sqz = gaussian_utils.squeezed_vacuum(s)
    for i in range(num_iterations):
        sigma = jsp.linalg.block_diag(sigma[2:, 2:], sqz)
        sigma = symplectic @ sigma @ symplectic.T
    return sigma[:-2, :-2]


@dataclass
class TomographyDataset:
    num_modes: int
    sigma: jnp.array
    projectors: jnp.array
    samples: jnp.array


def single_mode_dataset(
    num_angles: int = 50, num_samples: int = 1000, seed: int = 0
) -> TomographyDataset:
    sigma = _cov_single_mode_squeezed_state()
    angles = jnp.linspace(0, jnp.pi, num_angles, endpoint=False)
    projectors = gaussian_utils.get_homodyne_projectors(angles, 1)
    samples = gaussian_utils.generate_homodyne_samples(
        sigma, projectors, num_samples=num_samples, seed=seed
    )
    return TomographyDataset(
        num_modes=1, sigma=sigma, projectors=projectors, samples=samples
    )


def _triangle(t: np.ndarray, frequency: float) -> np.ndarray:
    ramp, _ = np.modf(t * frequency)
    triangle = np.minimum(2 * ramp, 2 - 2 * ramp)
    return triangle


def tms_dataset(
    num_angles: int = 100, num_samples: int = 500, seed: int = 0
) -> TomographyDataset:
    sigma = _cov_tms()

    t = np.arange(num_angles) / num_angles
    angles = np.zeros((num_angles, 2))
    angles[:, 0] = np.pi * _triangle(t, 10)
    angles[:, 1] = np.pi * _triangle(t, 10 * np.sqrt(3))

    projectors = gaussian_utils.get_homodyne_projectors(angles, 2)
    samples = gaussian_utils.generate_homodyne_samples(
        sigma, projectors, num_samples=num_samples, seed=seed
    )
    return TomographyDataset(
        num_modes=2, sigma=sigma, projectors=projectors, samples=samples
    )


def linear_cluster_dataset(
    num_angles: int = 50,
    num_samples: int = 1_000,
    seed: int = 1000,
    window_size: int = 4,
) -> TomographyDataset:
    sigma = _cov_linear_cluster()
    angles = jnp.linspace(0, jnp.pi, num_angles, endpoint=False)
    projectors = gaussian_utils.get_homodyne_projectors(angles, sigma.shape[0] // 2)
    samples = gaussian_utils.generate_homodyne_samples(
        sigma,
        projectors,
        num_samples=num_samples,
        seed=seed,
        window_size=window_size,
    )
    return TomographyDataset(
        num_modes=window_size,
        sigma=sigma[: window_size * 2, : window_size * 2],
        projectors=gaussian_utils.get_homodyne_projectors(angles, window_size),
        samples=samples,
    )
