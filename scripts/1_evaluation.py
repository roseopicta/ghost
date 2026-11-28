"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Main script for benchmarks
"""

from pathlib import Path

import matplotlib as mpl

import matplotlib.colors as mcolors
from matplotlib.ticker import FuncFormatter
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from cycler import cycler
from matplotlib import rc
from matplotlib.patches import Patch
from tqdm import tqdm

from ghost import evaluation_datasets, gaussian_utils
from ghost.tomography import (
    mle_expectation_maximization,
    mle_gradient_ascent,
    mle_multiplicative_update,
    moment_matching,
)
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
    "pentagon-single": (
        evaluation_datasets.graph_state_dataset,
        dict(
            connectivity=2,
            num_modes=5,
            joint_homodyne=False,
            num_random_measurements=0,
            squeezing_dB=6,
            eta=0.5,
        ),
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
    "pentacle-single": (
        evaluation_datasets.graph_state_dataset,
        dict(
            connectivity=4,
            num_modes=5,
            joint_homodyne=False,
            num_random_measurements=0,
            squeezing_dB=6,
            eta=0.5,
        ),
    ),
    "pentacle-joint": (
        evaluation_datasets.graph_state_dataset,
        dict(
            connectivity=4,
            num_modes=5,
            joint_homodyne=True,
            num_random_measurements=0,
            squeezing_dB=6,
            eta=0.5,
        ),
    ),
}

METHODS = {
    "mm": (moment_matching.estimate, dict(num_reweighting_iterations=0)),
    "wmm": (moment_matching.estimate, dict(num_reweighting_iterations=1)),
    "em": (
        mle_expectation_maximization.estimate,
        dict(max_iterations=5000),
    ),
    "em-early": (
        mle_expectation_maximization.estimate,
        dict(
            max_iterations=5000,
            holdout_fraction=0.2,
            min_iterations_before_abort=250,
        ),
    ),
    "grad": (
        mle_gradient_ascent.estimate,
        dict(seed=None, lr=0.01, max_iterations=5000),
    ),
    "grad-early": (
        mle_gradient_ascent.estimate,
        dict(
            seed=None,
            lr=0.01,
            max_iterations=5000,
            holdout_fraction=0.2,
            min_iterations_before_abort=250,
        ),
    ),
    "mult-iter-clip": (
        mle_multiplicative_update.estimate,
        dict(max_iterations=5000, fix_method="iter-clip"),
    ),
    "mult-iter-clip-early": (
        mle_multiplicative_update.estimate,
        dict(
            max_iterations=5000,
            holdout_fraction=0.2,
            min_iterations_before_abort=25,
            fix_method="iter-clip",
        ),
    ),
    "mult-post-inflate": (
        mle_multiplicative_update.estimate,
        dict(max_iterations=5000, fix_method="post-inflate"),
    ),
    "mult-post-inflate-early": (
        mle_multiplicative_update.estimate,
        dict(
            max_iterations=5000,
            holdout_fraction=0.2,
            min_iterations_before_abort=25,
            fix_method="post-inflate",
        ),
    ),
}

sizes = {
    "small": 1000,
    "large": 10000,
}


def benchmark(dataset: str, size: str, method: str, seed: int):
    dataset_source, dataset_kwargs = datasets[dataset]
    if callable(dataset_source):
        d = dataset_source(
            num_samples=sizes[size],
            seed=seed,
            **dataset_kwargs,
        )
    else:
        d = dataset_source

    estimate, estimate_kwargs = METHODS[method]
    if "seed" in estimate_kwargs:
        estimate_kwargs = estimate_kwargs | {"seed": seed}

    sigmas = [estimate(d.samples, d.measured_modes, **estimate_kwargs)]

    fidelity = np.median([gaussian_utils.fidelity(d.sigma, s) for s in sigmas])
    ll = np.median(
        [float(log_likelihood_from_samples(s, d.samples, d.measured_modes)) for s in sigmas]
    )
    return fidelity, ll


def run_benchmarks(num_repeats: int = 3, output_path: str = "results/1_evaluation.csv"):
    combos = [
        (dataset, size, method)
        for dataset in datasets
        for size in sizes
        for method in METHODS
    ]
    data = []

    combo_progress = tqdm(combos, desc="Combination", leave=True)
    for dataset, size, method in combo_progress:
        combo_progress.set_postfix_str(f"{dataset}-{size}:{method}")
        for seed in tqdm(range(num_repeats), desc="Seed", leave=False):
            fidelity, ll = benchmark(dataset, size, method, seed)
            data.append(
                {
                    "seed": seed,
                    "fidelity": fidelity,
                    "ll": ll,
                    "method": method,
                    "dataset": dataset,
                    "size": size,
                    "dataset_full": f"{dataset}-{size}",
                }
            )
        pd.DataFrame(data).to_csv(output_path)


def plot_fidelity_boxplot(
    ax,
    csv_path,
    dataset_full_values,
    method_values,
    limit,
    log_scale=True,
    aliases={},
):
    df = pd.read_csv(csv_path)
    plot_df = df.loc[
        df["dataset_full"].isin(dataset_full_values) & df["method"].isin(method_values)
    ].copy()

    datasets = [
        value
        for value in dataset_full_values
        if value in plot_df["dataset_full"].unique()
    ]
    methods = [value for value in method_values if value in plot_df["method"].unique()]

    colors = {method: f"C{i}" for i, method in enumerate(methods)}

    def darken(color):
        return tuple(value * 0.7 for value in mcolors.to_rgb(color))

    x_positions = np.arange(len(datasets))
    group_width = 0.75
    box_width = group_width / max(len(methods), 1) * 0.75
    offsets = np.linspace(
        -group_width / 2 + group_width / (2 * len(methods)),
        group_width / 2 - group_width / (2 * len(methods)),
        len(methods),
    )
    for method_index, method in enumerate(methods):
        color = colors[method]

        for dataset_index, dataset_full in enumerate(datasets):
            values = 1 - plot_df.loc[
                (plot_df["dataset_full"] == dataset_full)
                & (plot_df["method"] == method),
                "fidelity",
            ].to_numpy()
            values = np.maximum(values, 0.0)
            ax.boxplot(
                values,
                positions=[x_positions[dataset_index] + offsets[method_index]],
                widths=box_width,
                patch_artist=True,
                boxprops={
                    "facecolor": color,
                    "alpha": 0.5,
                    "edgecolor": color,
                },
                medianprops={"color": darken(color), "linewidth": 1.5},
                whiskerprops={"color": color},
                capprops={"color": color},
                flierprops={
                    "marker": "o",
                    "alpha": 0.3,
                    "markeredgecolor": color,
                    "markerfacecolor": "none",
                    "markersize": 5,
                },
            )

    dataset_labels = []
    for dataset_full in datasets:
        labels = (
            plot_df.loc[plot_df["dataset_full"] == dataset_full, "dataset_full"]
            .dropna()
            .unique()
        )
        dataset_labels.append(str(labels[0]) if len(labels) == 1 else str(dataset_full))


    if log_scale:
        ax.set_yscale("log")
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda error, _: f"{1 - error:g}")
    )
    ax.set_ylabel("Fidelity")
    ax.set_ylim(limit)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(dataset_labels, rotation=33, ha="right")

    ax.legend(
        handles=[
            Patch(
                facecolor=colors[method],
                edgecolor=colors[method],
                alpha=0.5,
                label=aliases.get(method, method),
            )
            for method in methods
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=len(methods),
        frameon=False,
    )

    ax.grid(axis="y", alpha=0.2)


def plot_results():

    dataset_full_values = [
        "wire-small",
        "pentagon-single-small",
        "pentagon-joint-small",
        "pentacle-single-small",
        "pentacle-joint-small",
        "wire-large",
        "pentagon-single-large",
        "pentagon-joint-large",
        "pentacle-single-large",
        "pentacle-joint-large",
    ]

    method_values = [
        "wmm",
        "em",
        "em-early",
        "grad",
        "grad-early",
    ]
    aliases = {
        "wmm": "Moment matching",
        "em": "EM",
        "em-early": "EM, early stopping",
        "grad": "Adam",
        "grad-early": "Adam, early stopping",
    }

    rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
    rc("text", usetex=True)
    tab10 = mpl.colormaps["tab10"].colors
    TELECOM_PALETTE = [
        "#540D8C",
        "#B82370",
        tab10[3],
        tab10[0],
        tab10[1],
        tab10[2],
    ]
    mpl.rcParams["axes.prop_cycle"] = cycler(color=TELECOM_PALETTE)

    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    plot_fidelity_boxplot(
        ax,
        Path("results/1_evaluation_all.csv"),
        dataset_full_values,
        method_values,
        [0.25, 0.001],
        log_scale=True,
        aliases=aliases,
    )
    fig.tight_layout()
    fig.savefig("results/1_evaluation.pdf")
    plt.show()


if __name__ == "__main__":
    # run_benchmarks(25, "only_wmm.csv")
    plot_results()
