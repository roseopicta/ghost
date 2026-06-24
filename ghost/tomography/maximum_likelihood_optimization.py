# MIT License
#
# Copyright (c) 2026 Émilie Gillet [emilie.gillet@etu.sorbonne-universite.fr]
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

from typing import List, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from tqdm.auto import tqdm


@jax.jit
def batch_log_likelihood(
    sigma: jnp.ndarray, samples: jnp.ndarray, projector: jnp.ndarray
) -> float:
    cov = projector @ sigma @ projector.T

    _, logdet = jnp.linalg.slogdet(cov)
    mahalanobis = jnp.sum(samples * jnp.linalg.solve(cov, samples.T).T)
    n = samples.shape[0]
    d = cov.shape[0]
    return -0.5 * (mahalanobis + n * logdet + n * d * jnp.log(2 * jnp.pi))


@jax.jit
def log_likelihood(
    sigma: jnp.ndarray, samples: jnp.ndarray, projectors: jnp.ndarray
) -> float:
    ll = jax.vmap(batch_log_likelihood, in_axes=(None, 0, 0))
    return jnp.sum(ll(sigma, samples, projectors))


def full_covariance_matrix_triu(
    sigma_values: jnp.ndarray, num_modes: int
) -> jnp.ndarray:
    indices = jnp.triu_indices(num_modes * 2)
    sigma = jnp.zeros((num_modes * 2, num_modes * 2))
    sigma = sigma.at[indices].set(sigma_values)
    return sigma + sigma.T


def full_covariance_matrix_symplectic(
    theta: jnp.ndarray, num_modes: int
) -> jnp.ndarray:
    n, m = num_modes, 2 * num_modes
    omega = jnp.block(
        [[jnp.zeros((n, n)), jnp.eye(n)], [-jnp.eye(n), jnp.zeros((n, n))]]
    )
    indices = jnp.triu_indices(m)

    T = jnp.zeros((m, m), dtype=jnp.float32)
    T = T.at[indices].set(theta[n:])
    T = T + T.T - jnp.diag(jnp.diag(T))

    A = omega @ T / 2
    # S = (jnp.eye(m) + A) @ jnp.linalg.inv(jnp.eye(m) - A)
    I = jnp.eye(m)
    S = jnp.linalg.solve(I - A, I + A)

    # lam = 1 + theta[:n] ** 2
    lam = 1 + jnp.exp(-2.0 + theta[:n])
    D = jnp.diag(jnp.concatenate([lam, lam]))
    return S @ D @ S.T


def estimate(
    samples: jnp.ndarray,
    projectors: jnp.ndarray,
    lr: float = 0.05,
    max_iterations: int = 2_000,
    convergence_threshold: float = 0.1,
    symplectic: bool = True,
    seed: int = 0,
) -> np.ndarray:
    num_modes = projectors.shape[2] // 2

    if not symplectic:
        full_covariance_matrix_fn = full_covariance_matrix_triu
        sigma_l_0 = jnp.eye(num_modes * 2)
        params = sigma_l_0[jnp.triu_indices(num_modes * 2)]
    else:
        full_covariance_matrix_fn = full_covariance_matrix_symplectic
        num_parameters = 2 * num_modes * (num_modes + 1)
        key = jax.random.PRNGKey(seed)
        params = jax.random.normal(key, (num_parameters,), dtype=jnp.float32) * 0.1

    @jax.jit
    def loss_fn(sigma_l_values):
        return -log_likelihood(
            full_covariance_matrix_fn(sigma_l_values, num_modes), samples, projectors
        )

    @jax.jit
    def update_step(params, opt_state):
        loss, grads = jax.value_and_grad(loss_fn)(params)
        grads = jnp.conj(grads)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(params)
    progress = tqdm(range(max_iterations), desc="Optimizing...", leave=True)
    prev_ll = 0.0
    for it in progress:
        params, opt_state, loss = update_step(params, opt_state)
        ll = -loss
        if abs(ll - prev_ll) < convergence_threshold:
            break
        prev_ll = ll
        if it % 10 == 0:
            progress.set_postfix(log_likelihood=ll)
    return full_covariance_matrix_fn(params, num_modes)
