"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Minimal example: pick a dataset, pick an estimator, look at the result
"""

import matplotlib.pyplot as plt

from ghost import evaluation_datasets, gaussian_utils
from ghost.tomography import (
    mle_expectation_maximization,
    mle_gradient_ascent,
    mle_multiplicative_update,
    moment_matching,
)
from ghost.tomography.common import log_likelihood_from_samples

# d = evaluation_datasets.single_mode_dataset(num_phase_values=50, num_samples=1000)
# d = evaluation_datasets.tms_dataset(num_phase_values=50, num_samples=1000)

d = evaluation_datasets.linear_cluster_dataset(
    num_phase_values=20, num_samples=10000, eta=0.9
)

# d = evaluation_datasets.graph_state_dataset(  # pentagon
#     connectivity=2, num_modes=5, num_samples=1000, squeezing_dB=6, eta=0.5
# )
# d = evaluation_datasets.graph_state_dataset(  # pentacle
#     connectivity=4, num_modes=5, num_samples=1000, squeezing_dB=6, eta=0.5
# )
# d = evaluation_datasets.graph_state_dataset(  # pentagon, one quadrature at a time
#     connectivity=2,
#     num_modes=5,
#     num_samples=1000,
#     squeezing_dB=6,
#     eta=0.5,
#     joint_homodyne=False,
# )

# sigma_hat = mle_gradient_ascent.estimate(d.samples, d.measured_modes)
# sigma_hat = mle_gradient_ascent.estimate(
#     d.samples, d.measured_modes, optimizer="adam", adam_lr=0.01, num_steps=2000
# )
# sigma_hat = mle_expectation_maximization.estimate(
#     d.samples, d.measured_modes, num_steps=2000
# )
# sigma_hat = mle_expectation_maximization.estimate(
#     d.samples, d.measured_modes, num_steps=2000, holdout_fraction=0.2
# )
# sigma_hat = mle_multiplicative_update.estimate(
#     d.samples, d.measured_modes, num_steps=2000, fix_method="iter-clip"
# )
sigma_hat = moment_matching.estimate(d.samples, d.measured_modes)
# sigma_hat = moment_matching.estimate(
#     d.samples, d.measured_modes, num_reweighting_iterations=1
# )

print(f"Physical: {gaussian_utils.is_physical_cov(sigma_hat)}")
print(f"Fidelity: {gaussian_utils.fidelity(d.sigma, sigma_hat):.4f}")
print(f"LL: {log_likelihood_from_samples(sigma_hat, d.samples, d.measured_modes):.1f}")

fig, axs = plt.subplots(1, 2, figsize=(8, 4))
gaussian_utils.plot_covariance_matrix(sigma_hat, title="Tomography", axs=axs[0])
gaussian_utils.plot_covariance_matrix(d.sigma, title="Ground truth", axs=axs[1])
fig.tight_layout()
plt.show()
