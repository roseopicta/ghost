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


from typing import Tuple

import jax
import jax.numpy as jnp
from tqdm.auto import tqdm

from ghost.tomography.maximum_likelihood_optimization import log_likelihood


def latent_samples_posterior_parameters(
    sigma: jnp.ndarray, q: jnp.ndarray, p: jnp.ndarray, regularization: float = 0.0
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    # r = jnp.linalg.inv(p @ sigma @ p.T)
    # sigma_p_r = sigma @ p.T @ r
    sigma_p_r = jnp.linalg.solve(p @ sigma @ p.T, p @ sigma.T).T
    mu = q @ sigma_p_r.T
    sigma = sigma - sigma_p_r @ p @ sigma
    sigma += regularization * jnp.eye(sigma.shape[0])
    return mu, sigma


def estimate(
    samples: jnp.ndarray,
    projectors: jnp.ndarray,
    max_iterations: int = 50,
    convergence_threshold: float = 0.1,
):
    num_modes = projectors.shape[2] // 2
    dim = 2 * num_modes
    sigma = jnp.eye(dim)
    num_samples = sum(s.shape[0] for s in samples)

    progress = tqdm(range(max_iterations), desc="Optimizing...", leave=True)

    prev_ll = 0
    for it in progress:
        # E
        @jax.jit
        def term(p, q):
            p_mu, p_sigma = latent_samples_posterior_parameters(sigma, q, p)
            return q.shape[0] * p_sigma + p_mu.T @ p_mu

        T = jax.vmap(term)(projectors, samples).sum(axis=0)

        # M
        sigma = T / num_samples
        ll = log_likelihood(sigma, samples, projectors)
        if abs(ll - prev_ll) < convergence_threshold:
            break
        prev_ll = ll

        if it % 10 == 0:
            progress.set_postfix(log_likelihood=ll)
    return sigma
