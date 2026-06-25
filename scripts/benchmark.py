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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ghost import gaussian_utils, synthetic_datasets
from ghost.tomography import (
    expectation_maximization,
    gibbs_sampling,
    likelihood_maximization,
    moment_matching,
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
        data.append(
            dict(
                is_physical=1.0 if gaussian_utils.is_physical_cov(s) else 0.0,
                fidelity=float(gaussian_utils.fidelity(sigma_true, s)),
                ll=float(
                    likelihood_maximization.log_likelihood(s, d.samples, d.projectors)
                ),
            )
        )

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

    ll = likelihood_maximization.log_likelihood(sigma_hat, d.samples, d.projectors)

    print(f"\tPhysical: {is_physical}")
    print(f"\tFidelity: {f:.3f}")
    print(f"\tLL: {ll:.3f}")
    print("------")


# d = synthetic_datasets.single_mode_dataset(num_samples=250, num_angles=8)
# d = synthetic_datasets.tms_dataset()
d = synthetic_datasets.linear_cluster_dataset(seed=0, num_angles=32, num_samples=1000)
# d = synthetic_datasets.graph_state_dataset(
#     3,
#     num_modes=5,
#     num_samples=2000,
#     seed=0,
#     joint_homodyne=True,
#     num_random_measurements=0,
#     squeezing_dB=6,
#     losses=0.3,
# )
# print(gaussian_utils.is_physical_cov(d.sigma))

sigma_hat = moment_matching.estimate(d.samples, d.projectors)
show_diagnostics(d, sigma_hat)

sigma_hat = likelihood_maximization.estimate(d.samples, d.projectors, seed=0, lr=0.01)
show_diagnostics(d, sigma_hat)

sigma_hat = expectation_maximization.estimate(d.samples, d.projectors)
show_diagnostics(d, sigma_hat)

sigma_samples = gibbs_sampling.sample(
    d.samples, d.projectors, num_samples=200, num_burn_in_samples=50
)
show_diagnostic_samples(d, sigma_samples)
