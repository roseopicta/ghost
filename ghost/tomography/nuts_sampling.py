"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Use NUTS to sample from posterior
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
    num_burn_in_samples: int = 50,
    num_samples: int = 500,
    step_size: float = 1e-3,
    seed: int = 1,
) -> jnp.ndarray:
    num_modes = measured_modes.shape[2] // 2
    key = jax.random.PRNGKey(seed)

    param = GibbsParametrization(num_modes)
    num_parameters = param.dimension
    theta_0 = jnp.zeros((num_parameters,))

    inverse_mass_matrix = jnp.ones((num_parameters,))

    covariances = empirical_covariances(samples)

    def logprob(theta):
        return log_likelihood_from_covariances(
            param.sigma(theta), covariances, measured_modes, samples.shape[1]
        )

    kernel = blackjax.nuts(
        logprob, step_size=step_size, inverse_mass_matrix=inverse_mass_matrix
    )

    state = kernel.init(theta_0)

    sigma_samples = []
    progress = tqdm(
        range(num_samples + num_burn_in_samples), desc="Sampling (NUTS)...", leave=False
    )
    step_fn = jax.jit(kernel.step)
    for it in progress:
        key, subkey = jax.random.split(key)
        state, _ = step_fn(subkey, state)
        sigma = param.sigma(state.position)
        if it >= num_burn_in_samples:
            sigma_samples.append(sigma)
        if it % 10 == 0:
            ll = log_likelihood_from_covariances(
                sigma, covariances, measured_modes, samples.shape[1]
            )
            progress.set_postfix(ll=ll)

    return jnp.stack(sigma_samples, axis=0)
