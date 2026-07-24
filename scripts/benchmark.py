"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Main script for benchmarks
"""

import jax
import matplotlib.pyplot as plt
import pandas as pd

from ghost import evaluation_datasets, gaussian_utils
from ghost.tomography import (
    expectation_maximization,
    gibbs_sampling,
    gradient_ascent,
    moment_matching,
    nested_sampling,
    nuts_sampling,
)


def show_diagnostic_samples(d, sigma_samples):
    sigma_true = d.sigma
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    gaussian_utils.plot_covariance_matrix(
        sigma_samples.mean(axis=0), title="Tomography", axs=axs[0]
    )
    gaussian_utils.plot_covariance_matrix(
        sigma_samples.std(axis=0), title="Tomography (heatmap)", axs=axs[1]
    )
    gaussian_utils.plot_covariance_matrix(sigma_true, title="Ground truth", axs=axs[2])
    fig.tight_layout()
    fig.savefig("matrices.pdf")

    data = []
    for s in sigma_samples:
        try:
            data.append(
                dict(
                    is_physical=1.0 if gaussian_utils.is_physical_cov(s) else 0.0,
                    fidelity=float(
                        gaussian_utils.fidelity(
                            sigma_true, gaussian_utils.make_physical(s)
                        )
                    ),
                    ll=float(
                        gradient_ascent.log_likelihood(s, d.samples, d.measured_modes)
                    ),
                )
            )
        except Exception as _:
            pass

    df = pd.DataFrame(data)
    print("Average stats")
    print(df.mean())


def show_diagnostics(d, sigma_hat):
    sigma_true = d.sigma
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    gaussian_utils.plot_covariance_matrix(sigma_hat, title="Tomography", axs=axs[0])
    gaussian_utils.plot_covariance_matrix(sigma_true, title="Ground truth", axs=axs[1])

    fig.tight_layout()
    # plt.show()
    fig.savefig("matrices.pdf")

    is_physical = gaussian_utils.is_physical_cov(sigma_hat)
    if not is_physical:
        sigma_hat = gaussian_utils.make_physical(sigma_hat)

    f = gaussian_utils.fidelity(sigma_true, sigma_hat)

    ll = gradient_ascent.log_likelihood(sigma_hat, d.samples, d.measured_modes)

    print(f"\tPhysical: {is_physical}")
    print(f"\tFidelity: {f:.3f}")
    print(f"\tLL: {ll:.3f}")
    print("------")


# d = evaluation_datasets.single_mode_dataset(num_samples=250, num_phase_values=8)
# d = evaluation_datasets.tms_dataset()
d = evaluation_datasets.linear_cluster_dataset(
    seed=0, num_phase_values=32, num_samples=1000
)
# d = evaluation_datasets.graph_state_dataset(
#     2,
#     num_modes=5,
#     num_samples=1000,
#     seed=0,
#     joint_homodyne=True,
#     num_random_measurements=0,
#     squeezing_dB=6,
#     losses=0.5,
# )

# print(gaussian_utils.is_physical_cov(d.sigma))

sigma_hat = moment_matching.estimate(d.samples, d.measured_modes)
show_diagnostics(d, sigma_hat)

# sigma_hat = gradient_ascent.estimate(d.samples, d.measured_modes, seed=0, lr=0.01)
# show_diagnostics(d, sigma_hat)

# sigma_hat = expectation_maximization.estimate(d.samples, d.measured_modes)
# show_diagnostics(d, sigma_hat)

# sigma_samples = gibbs_sampling.sample(
#     d.samples, d.measured_modes, num_samples=200, num_burn_in_samples=50
# )

# sigma_samples = nested_sampling.sample(d.samples, d.measured_modes)

# sigma_samples = nuts_sampling.sample(
#     d.samples, d.measured_modes, num_samples=100, symplectic=False
# )
# show_diagnostic_samples(d, sigma_samples)
