"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Main script for benchmarks
"""

from ghost.tomography.parametrization import GibbsParametrization, WilliamsonParametrization
import jax
import matplotlib.pyplot as plt
import pandas as pd

from ghost import evaluation_datasets, gaussian_utils
from ghost.tomography import (
    gibbs_sampling,
    mle_expectation_maximization,
    mle_gradient_ascent,
    mle_multiplicative_update,
    moment_matching,
    nested_sampling,
    nuts_sampling,
)
from ghost.tomography.common import log_likelihood_from_samples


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
                            sigma_true, gaussian_utils.clip_symplectic_eigenvalues(s)
                        )
                    ),
                    ll=float(log_likelihood_from_samples(s, d.samples, d.measured_modes)),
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
    gaussian_utils.plot_covariance_matrix(
        sigma_hat,
        title="Tomography",
        axs=axs[0],
        show_var_names=True,
        switch_xp_convention=True,
    )
    gaussian_utils.plot_covariance_matrix(
        sigma_true,
        title="Ground truth",
        axs=axs[1],
        show_var_names=True,
        switch_xp_convention=True,
    )

    fig.tight_layout()
    # plt.show()
    fig.savefig("matrices.pdf")

    is_physical = gaussian_utils.is_physical_cov(sigma_hat)

    f = gaussian_utils.fidelity(sigma_true, sigma_hat)

    ll = log_likelihood_from_samples(sigma_hat, d.samples, d.measured_modes)

    print(f"\tPhysical: {is_physical}")
    print(f"\tFidelity: {f:.3f}")
    print(f"\tLL: {ll:.3f}")
    print("------")


d_tms = evaluation_datasets.tms_dataset(num_phase_values=50, num_samples=1000)
d_wire = evaluation_datasets.linear_cluster_dataset(
    seed=1, num_phase_values=20, num_samples=20000, eta=0.7
)
# d_pentagon = evaluation_datasets.graph_state_dataset(
#     2,
#     num_modes=5,
#     num_samples=1000,
#     seed=0,
#     joint_homodyne=True,
#     num_random_measurements=0,
#     squeezing_dB=6,
#     eta=0.5,
# )
# d_pentacle = evaluation_datasets.graph_state_dataset(
#     4,
#     num_modes=5,
#     num_samples=50000,
#     seed=0,
#     joint_homodyne=True,
#     num_random_measurements=0,
#     squeezing_dB=6,
#     eta=0.5,
# )

d = d_wire
# print(gaussian_utils.is_physical_cov(d.sigma))

# sigma_hat_mm = moment_matching.estimate(d.samples, d.measured_modes, num_reweighting_iterations=1)
# show_diagnostics(d, sigma_hat_mm)

# sigma_hat = mle_gradient_ascent.estimate(d.samples, d.measured_modes, seed=0, lr=0.01, max_iterations=500, parameterization_cls=GibbsParametrization)
# show_diagnostics(d, sigma_hat)

# sigma_hat = mle_expectation_maximization.estimate(
#     d.samples, d.measured_modes, max_iterations=500, holdout_fraction=0.0, min_iterations_before_abort=250
# )
# show_diagnostics(d, sigma_hat)



# sigma_hat = mle_multiplicative_update.estimate(
#     d.samples,
#     d.measured_modes,
#     max_iterations=5000,
#     holdout_fraction=0.0,
#     min_iterations_before_abort=500,
#     fix_method="post-inflate",
# )
# show_diagnostics(d, sigma_hat)


sigma_samples = gibbs_sampling.sample(
    d.samples, d.measured_modes, num_samples=200, num_burn_in_samples=50
)

# sigma_samples = nested_sampling.sample(d.samples, d.measured_modes)

# sigma_samples = nuts_sampling.sample(d.samples, d.measured_modes, num_samples=100)

show_diagnostic_samples(d, sigma_samples)
