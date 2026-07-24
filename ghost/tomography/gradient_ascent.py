"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Direct maximization of likelihood using gradient ascent (Adam)
"""

from typing import List, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from tqdm.auto import tqdm

from ghost.tomography.common import (
    log_likelihood,
    theta_to_full_covariance_matrix,
)


def estimate(
    samples: jnp.ndarray,
    measured_modes: jnp.ndarray,
    lr: float = 0.05,
    max_iterations: int = 2_000,
    convergence_threshold: float = 0,
    seed: int = 0,
) -> np.ndarray:
    num_modes = measured_modes.shape[2] // 2

    num_parameters = 2 * num_modes * (num_modes + 1)
    key = jax.random.PRNGKey(seed)
    theta = jax.random.normal(key, (num_parameters,), dtype=jnp.float32) * 0.1

    def loss_fn(theta):
        return -log_likelihood(
            theta_to_full_covariance_matrix(theta, num_modes), samples, measured_modes
        )

    @jax.jit
    def update_step(theta, opt_state):
        loss, grads = jax.value_and_grad(loss_fn)(theta)
        grads = jnp.conj(grads)
        updates, opt_state = optimizer.update(grads, opt_state, theta)
        theta = optax.apply_updates(theta, updates)
        return theta, opt_state, loss

    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(theta)
    progress = tqdm(range(max_iterations), desc="Optimizing (Adam)...", leave=True)
    prev_ll = 0.0
    for it in progress:
        theta, opt_state, loss = update_step(theta, opt_state)
        ll = -loss
        if abs(ll - prev_ll) < convergence_threshold:
            break
        prev_ll = ll
        if it % 10 == 0:
            progress.set_postfix(ll=ll)
    return theta_to_full_covariance_matrix(theta, num_modes)
