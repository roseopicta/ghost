"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Main script for benchmarks
"""

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cycler import cycler
from matplotlib import rc
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from tqdm import tqdm

from ghost import evaluation_datasets, gaussian_utils
from ghost.tomography import (
    mle_expectation_maximization,
    mle_gradient_ascent,
)


def record_trajectory(method: str, num_samples: int, seed: int):
    d = evaluation_datasets.graph_state_dataset(
        connectivity=2,
        num_modes=5,
        joint_homodyne=False,
        num_random_measurements=0,
        squeezing_dB=6,
        num_samples=num_samples,
        seed=seed,
        eta=0.5,
    )

    if method == "em":
        sigmas = mle_expectation_maximization.estimate(
            d.samples,
            d.measured_modes,
            max_iterations=20000,
            min_iterations_before_abort=100_000,
            holdout_fraction=0.2,
            diagnostic_step_size=10,
        )
    else:
        sigmas = mle_gradient_ascent.estimate(
            d.samples,
            d.measured_modes,
            max_iterations=20000,
            lr=0.01,
            holdout_fraction=0.2,
            min_iterations_before_abort=100_000,
            diagnostic_step_size=10,
        )
    iterations = range(0, 20000, 10)
    data = []
    for (sigma, ll, holdout_ll), it in zip(sigmas, iterations):
        fidelity = gaussian_utils.fidelity(d.sigma, sigma)
        data.append(
            dict(
                num_samples=num_samples,
                method=method,
                it=it,
                fidelity=float(fidelity),
                ll=float(ll),
                holdout_ll=float(holdout_ll),
                seed=seed,
            )
        )
    return data


COLORS = {"ll": "C0", "holdout_ll": "C1", "fidelity": "C2"}


def _positive_floor(values: np.ndarray) -> float:
    positive = values[np.isfinite(values) & (values > 0)]
    return float(positive.min() / 2) if positive.size else 1e-12


def _plot_fidelity(ax: plt.Axes, panel: pd.DataFrame) -> None:
    values = panel
    errors = 1.0 - np.clip(values["fidelity"].to_numpy(dtype=float), 0.0, 1.0)
    floor = _positive_floor(errors)

    for _, trajectory in values.groupby("seed", sort=False):
        error = 1.0 - np.clip(trajectory["fidelity"].to_numpy(dtype=float), 0.0, 1.0)
        ax.plot(
            trajectory["it"],
            np.maximum(error, floor),
            color=COLORS["fidelity"],
            alpha=0.1,
            linewidth=0.8,
        )

    mean = values.groupby("it", as_index=False, sort=True)["fidelity"].mean()
    mean_error = 1.0 - np.clip(mean["fidelity"].to_numpy(dtype=float), 0.0, 1.0)
    ax.plot(
        mean["it"],
        np.maximum(mean_error, floor),
        color=COLORS["fidelity"],
        linewidth=1.2,
    )

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda error, _: f"{1.0 - error:g}"))
    ax.set_ylim(1, 0.01)
    ax.set_yinverted(True)
    ax.grid(axis="y", which="both", alpha=0.18, linewidth=0.6)


def _plot_log_likelihoods(ax: plt.Axes, panel: pd.DataFrame) -> None:
    floor = {"ll": 0, "holdout_ll": 0.01}
    for metric in ("ll", "holdout_ll"):
        values = panel
        all_gaps = []
        x = None
        for _, trajectory in values.groupby("seed", sort=False):
            gap = trajectory[metric].to_numpy(dtype=float)
            gap = gap.max() - gap + floor[metric]
            x = trajectory["it"]
            ax.plot(
                x,
                gap,
                color=COLORS[metric],
                alpha=0.1,
                linewidth=0.8,
            )
            all_gaps.append(gap)
        all_gaps = np.array(all_gaps)
        ax.plot(
            x,
            np.mean(all_gaps, axis=0), #all_gaps[0],
            color=COLORS[metric],
            linewidth=1.2,
        )

    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlim([50, 10_000])


def compute_trajectories():
    data = []
    methods = ["em", "grad"]
    sizes = [1000, 20_000]
    num_seeds = 25
    params = [
        (method, size, seed)
        for method in methods
        for size in sizes
        for seed in range(num_seeds)
    ]
    for args in tqdm(params, desc="param comb"):
        data += record_trajectory(*args)
        df = pd.DataFrame(data)
        df.to_csv("results/2_trajectories.csv")


def plot_trajectories():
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

    df = pd.read_csv("results/2_trajectories.csv")
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 7),
        sharex=True,
        constrained_layout=False,
    )

    methods = ["em", "grad"]
    sample_counts = [1000, 10000]

    for row, method in enumerate(methods):
        for col, num_samples in enumerate(sample_counts):
            ax_fidelity = axes[row, col]
            panel = df.loc[
                (df["method"] == method) & (df["num_samples"] == num_samples)
            ]
            _plot_fidelity(ax_fidelity, panel)
            ax_ll = ax_fidelity.twinx()
            _plot_log_likelihoods(ax_ll, panel)

            if row == 0:
                ax_fidelity.set_title(f"$K = {num_samples}$")
            if col == 0:
                ax_fidelity.set_ylabel("Fidelity")
            if col == 1:
                ax_ll.set_ylabel("Log-likelihood gap")
            if row == 1:
                ax_fidelity.set_xlabel("Iteration")

    legend_handles = [
        Line2D([0], [0], color=COLORS["ll"], linewidth=1.8, label="Log-likelihood (training set)"),
        Line2D(
            [0],
            [0],
            color=COLORS["holdout_ll"],
            linewidth=1.8,
            label="Log-likelihood (hold-out set)",
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["fidelity"],
            linewidth=1.8,
            label="Fidelity",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(left=0.14, right=0.88, bottom=0.14, hspace=0.18, wspace=0.32)
    fig.text(0.02, 0.70, "EM", rotation=90, va="center", ha="center", fontweight="bold")
    fig.text(
        0.02,
        0.32,
        "Direct optimization",
        rotation=90,
        va="center",
        ha="center",
        fontweight="bold",
    )
    fig.savefig("results/2_trajectories.pdf", bbox_inches="tight")


if __name__ == "__main__":
    # compute_trajectories()
    plot_trajectories()
