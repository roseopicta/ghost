"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Direct maximization of likelihood with the multiplicative update of Rehacek et al.
"""

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
from tqdm.auto import tqdm

from ghost.gaussian_utils import clip_symplectic_eigenvalues, add_noise_until_physical
from ghost.tomography.common import (
    empirical_covariances,
    log_likelihood_from_covariances,
    prepare_holdout_set,
)


def estimate(
    samples: jnp.ndarray,
    measured_modes: jnp.ndarray,
    max_iterations: int = 100,
    min_iterations_before_abort: int = 20,
    convergence_threshold: float = 0,
    holdout_fraction: float = 0.0,
    sigma_init: Optional[jnp.ndarray] = None,
    fix_method: str = "none",
    seed: int = 0,
):
    # "none": yolo
    # "iter-X": apply X at each iteration
    # "post-X": apply X at the end of the optimization loop
    # X is clip for symplectic eingenvalue clipping, inflate for noise addition
    # None of them are really doing the right thing
    allowed_fix_methods = ["none", "iter-clip", "iter-inflate", "post-clip", "post-inflate"]
    if fix_method not in allowed_fix_methods:
        raise ValueError(f"Invalid fix_method argument. Must be one of {allowed_fix_methods}, received: {fix_method}")

    num_modes = measured_modes.shape[2] // 2
    if sigma_init is not None:
        sigma = sigma_init
    else:
        sigma = jnp.eye(2 * num_modes)

    key = jax.random.PRNGKey(seed)
    samples, holdout_samples = prepare_holdout_set(samples, holdout_fraction, key)
    num_samples, num_holdout_samples = samples.shape[1], holdout_samples.shape[1]
    sample_covariances = empirical_covariances(samples)
    holdout_covariances = empirical_covariances(holdout_samples)

    progress = tqdm(
        range(max_iterations), desc="Optimizing (multiplicative update)...", leave=False
    )

    @jax.jit
    def multiplicative_step(sigma) -> Tuple[jnp.ndarray, float, float]:
        measured_covariances = jnp.einsum(
            "hai,ij,hbj->hab", measured_modes, sigma, measured_modes
        )
        inverse_covariances_times_modes = jnp.linalg.solve(
            measured_covariances, measured_modes
        )
        D = jnp.einsum(
            "hai,haj->ij", measured_modes, inverse_covariances_times_modes
        )
        R = jnp.einsum(
            "hai,hab,hbj->ij",
            inverse_covariances_times_modes,
            sample_covariances,
            inverse_covariances_times_modes,
        )

        A = jnp.linalg.solve(D, R)
        sigma = A @ sigma @ A.T
        if fix_method == "iter-clip":
            sigma = clip_symplectic_eigenvalues(sigma)
        elif fix_method == "iter-inflate":
            sigma = add_noise_until_physical(sigma)
        ll = log_likelihood_from_covariances(
            sigma, sample_covariances, measured_modes, num_samples
        )
        holdout_ll = log_likelihood_from_covariances(
            sigma, holdout_covariances, measured_modes, num_holdout_samples
        )
        return sigma, ll, holdout_ll

    prev_ll = 0
    best_holdout_ll = -jnp.inf
    for it in progress:
        sigma, ll, holdout_ll = multiplicative_step(sigma)
        best_holdout_ll = max(holdout_ll, best_holdout_ll)
        if abs(ll - prev_ll) < convergence_threshold:
            progress.set_postfix_str(f"{progress.postfix}, converged")
            break
        if holdout_ll < best_holdout_ll and it > min_iterations_before_abort:
            progress.set_postfix_str(f"{progress.postfix}, overfitting")
            break
        prev_ll = ll

        if it % 10 == 0:
            if holdout_fraction > 0:
                progress.set_postfix(ll=ll, holdout_ll=holdout_ll)
            else:
                progress.set_postfix(ll=ll)

    if fix_method == "post-clip":
        sigma = clip_symplectic_eigenvalues(sigma)
    elif fix_method == "post-inflate":
        sigma = add_noise_until_physical(sigma)
    return sigma
