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


import jax
import jax.numpy as jnp
from tqdm.auto import tqdm

from ghost.tomography.expectation_maximization import latent_samples_posterior_parameters
from ghost.tomography.maximum_likelihood_optimization import log_likelihood


def sample_inverse_wishart(
    psi: jnp.ndarray, nu: jnp.ndarray, key: jax.Array
) -> jnp.ndarray:
    d = psi.shape[0]
    psi_inv = jnp.linalg.inv(psi)
    L = jnp.linalg.cholesky(psi_inv)
    key, subkey = jax.random.split(key)
    Z = jax.random.normal(subkey, (nu, d))
    W = (L @ Z.T) @ (Z @ L.T)
    sigma_sample = jnp.linalg.solve(W, jnp.eye(d))
    return sigma_sample, key


def sample(
    samples: jnp.ndarray,
    projectors: jnp.ndarray,
    num_samples: int = 10,
    num_burn_in_samples: int = 5,
    seed: int = 1,
) -> jnp.ndarray:
    num_modes = projectors.shape[2] // 2
    dim = 2 * num_modes

    wishart_dof = dim
    prior_scale = jnp.eye(dim)

    sigma = jnp.eye(dim)
    num_quadrature_samples = sum(s.shape[0] for s in samples)

    key = jax.random.PRNGKey(seed)

    sigma_samples = []
    progress = tqdm(
        range(num_samples + num_burn_in_samples), desc="Gibbs sampling", leave=True
    )
    for it in progress:
        S = 0.0
        for p, q in zip(projectors, samples):
            p_mu, p_sigma = latent_samples_posterior_parameters(
                sigma, q, p, regularization=1e-4
            )
            key, subkey = jax.random.split(key)
            x = jax.random.multivariate_normal(subkey, mean=p_mu, cov=p_sigma)
            S = S + x.T @ x
        psi_post = prior_scale + S
        nu_post = wishart_dof + num_quadrature_samples
        sigma, key = sample_inverse_wishart(psi_post, nu_post, key)
        if it >= num_burn_in_samples:
            sigma_samples.append(sigma)
        if it % 10 == 0:
            ll = log_likelihood(sigma, samples, projectors)
            progress.set_postfix(log_likelihood=ll)
    return jnp.stack(sigma_samples, axis=0)
