"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Use NSS (nested slice sampling) to sample from posterior
"""

import blackjax
import jax
import jax.numpy as jnp
from tqdm.auto import tqdm

from ghost.tomography.common import (
    empirical_covariances,
    log_likelihood_from_covariances,
)
from ghost.tomography.parametrization import GibbsParametrization


def sample(
    samples: jnp.ndarray,
    measured_modes: jnp.ndarray,
    num_live_points: int = 500,
    num_delete: int = 100,
    seed: int = 1,
) -> jnp.ndarray:
    num_modes = measured_modes.shape[2] // 2
    key = jax.random.PRNGKey(seed)

    param = GibbsParametrization(num_modes)
    num_parameters = param.dimension
    key, subkey = jax.random.split(key)
    theta_0 = (
        jax.random.normal(subkey, (num_live_points, num_parameters), dtype=jnp.float32)
        * 0.1
    )

    covariances = empirical_covariances(samples)

    def logprob(theta):
        return log_likelihood_from_covariances(
            param.sigma(theta), covariances, measured_modes, samples.shape[1]
        )

    def logprior(theta):
        return -jnp.sum(theta**2)

    print(num_parameters)

    num_inner_steps = num_parameters * 2
    kernel = blackjax.nss(
        logprob, logprior, num_delete=num_delete, num_inner_steps=num_inner_steps
    )

    live = kernel.init(theta_0)
    dead = []
    step_fn = jax.jit(kernel.step)
    with tqdm(desc="Dead points", unit=" dead points") as progress:
        while live.integrator.logZ_live - live.integrator.logZ > 0.0:
            key, subkey = jax.random.split(key, 2)
            live, dead_info = step_fn(subkey, live)
            dead.append(dead_info)
            progress.update(num_delete)

    dead = blackjax.ns.utils.finalise(live, dead)
    print(dead.particles.shape)

    # sigma_samples = []
    # progress = tqdm(
    #     range(num_samples + num_burn_in_samples), desc="Sampling (NUTS)..."
    # )
    # step_fn = jax.jit(kernel.step)

    # for it in progress:
    #     key, subkey = jax.random.split(key)
    #     live, dead = step_fn(subkey, live)
    #     sigma = theta_to_full_covariance_matrix(state.position, num_modes)
    #     if it >= num_burn_in_samples:
    #         sigma_samples.append(sigma)
    #     if it % 10 == 0:
    #         ll = log_likelihood(sigma, samples, measured_modes)
    #         progress.set_postfix(ll=ll)
    # return jnp.stack(sigma_samples, axis=0)
