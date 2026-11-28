"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Main script for benchmarks
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cycler import cycler
from matplotlib import rc
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from tqdm import tqdm

from ghost import evaluation_datasets, gaussian_utils
from ghost.tomography import nuts_sampling
from ghost.tomography.common import log_likelihood_from_samples

datasets = {
    "tms": (
        evaluation_datasets.tms_dataset,
        dict(num_phase_values=50, eta=1.0),
    ),
    "wire": (
        evaluation_datasets.linear_cluster_dataset,
        dict(num_phase_values=20, eta=0.9),
    ),
    "pentagon-joint": (
        evaluation_datasets.graph_state_dataset,
        dict(
            connectivity=2,
            num_modes=5,
            joint_homodyne=True,
            num_random_measurements=0,
            squeezing_dB=6,
            eta=0.5,
        ),
    ),
}

sizes = {
    "small": 1000,
    "large": 10000,
}


def sample(dataset: str, size: str, seed: int):
    dataset_source, dataset_kwargs = datasets[dataset]
    if callable(dataset_source):
        d = dataset_source(
            num_samples=sizes[size],
            seed=seed,
            **dataset_kwargs,
        )
    else:
        d = dataset_source

    return nuts_sampling.sample(
        d.samples, d.measured_modes, num_burn_in_samples=100, num_samples=250
    )


def run_samplers(num_repeats: int = 3, output_path: str = "results/1_evaluation.csv"):
    combos = [(dataset, size) for dataset in datasets for size in sizes]
    combo_progress = tqdm(combos, desc="Combination", leave=True)
    for dataset, size in combo_progress:
        combo_progress.set_postfix_str(f"{dataset}-{size}")
        samples = sample(dataset, size, 0)
        np.save(f"results/samples/{dataset}_{size}.npy", np.asarray(samples))


def plot_samples():
    rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
    rc("text", usetex=True)

    tab10 = mpl.colormaps["tab10"].colors  # pyright: ignore [reportAttributeAccessIssue]
    TELECOM_PURPLE = "#540D8C"
    TELECOM_FUCHSIA = "#B82370"
    TELECOM_PURPLE_DARK = "#3F0669"
    TELECOM_FUCHSIA_DARK = "#8A1254"
    new_order = [
        TELECOM_PURPLE,
        TELECOM_FUCHSIA,
        tab10[3],
        tab10[0],
        tab10[1],
        tab10[2],
    ]
    TELECOM_CYCLER = cycler(color=new_order)
    mpl.rcParams["axes.prop_cycle"] = cycler(color=TELECOM_CYCLER)
    TELECOM_DIVERGING_COLORMAP = mpl.colors.LinearSegmentedColormap.from_list(
        "custom_diverging",
        [
            TELECOM_FUCHSIA_DARK,
            TELECOM_FUCHSIA,
            "#ffffff",
            TELECOM_PURPLE,
            TELECOM_PURPLE_DARK,
        ],
        N=256,
    )

    TELECOM_COLORMAP = mpl.colors.LinearSegmentedColormap.from_list(
        "custom",
        [
            TELECOM_FUCHSIA_DARK,
            TELECOM_FUCHSIA,
            TELECOM_PURPLE,
            "#ff0000",
            "#ff8000",
        ],
        N=256,
    )

    fig, axs = plt.subplots(3, 6, figsize=(12, 6))
    for i, dataset in enumerate(datasets):
        for j, size in enumerate(sizes):
            dataset_source, dataset_kwargs = datasets[dataset]
            if callable(dataset_source):
                d = dataset_source(
                    num_samples=sizes[size],
                    seed=0,
                    **dataset_kwargs,
                )
            else:
                d = dataset_source
            sigma_samples = np.load(f"results/samples/{dataset}_{size}.npy")

            sigma_true = d.sigma
            gaussian_utils.plot_covariance_matrix(
                sigma_samples.mean(axis=0),
                axs=axs[i, j * 3],
                cmap=TELECOM_DIVERGING_COLORMAP,
            )
            pcm = axs[i, j * 3 + 1].imshow(
                sigma_samples.std(axis=0),
                cmap=TELECOM_COLORMAP, vmin=0)
            plt.colorbar(pcm, ax=axs[i, j * 3 + 1], fraction=0.046, pad=0.04)

            fid = [
                min(
                    float(
                        gaussian_utils.fidelity(
                            sigma_true, gaussian_utils.clip_symplectic_eigenvalues(s)
                        )
                    ),
                    1,
                )
                for s in sigma_samples
            ]
            axs[i, j * 3 + 2].hist(fid)
            axs[i, j * 3 + 2].set_xlabel("Fidelity")
    fig.tight_layout()
    fig.savefig("results/4_bayesian.pdf")


if __name__ == "__main__":
    # run_samplers()
    plot_samples()
