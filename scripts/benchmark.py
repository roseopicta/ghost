"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Benchmark of all estimators: fidelity, likelihood, speed,
  physicality and convergence. Writes tables and plots to results/.
"""

import logging
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from tqdm import tqdm

from ghost import evaluation_datasets, gaussian_utils, plot_colors, postprocessing
from ghost.tomography import (
    mle_expectation_maximization,
    mle_fisher_scoring,
    mle_gradient_ascent,
    mle_multiplicative_update,
    moment_matching,
)
from ghost.tomography.common import log_likelihood_from_samples

RESULTS = Path("results")
NUM_SEEDS = 10
SIZES = [1000, 10000]
LL_GAP_FLOOR = 1e-7  # float32 resolution of the log-likelihood per sample

GRAPH = dict(num_modes=5, squeezing_dB=6, eta=0.5)
DATASETS = {
    "tms": (evaluation_datasets.tms_dataset, dict(num_phase_values=50)),
    "wire": (
        evaluation_datasets.linear_cluster_dataset,
        dict(num_phase_values=20, eta=0.9),
    ),
    "pentagon-single": (
        evaluation_datasets.graph_state_dataset,
        dict(connectivity=2, joint_homodyne=False, **GRAPH),
    ),
    "pentagon-joint": (
        evaluation_datasets.graph_state_dataset,
        dict(connectivity=2, joint_homodyne=True, **GRAPH),
    ),
    "pentacle-single": (
        evaluation_datasets.graph_state_dataset,
        dict(connectivity=4, joint_homodyne=False, **GRAPH),
    ),
    "pentacle-joint": (
        evaluation_datasets.graph_state_dataset,
        dict(connectivity=4, joint_homodyne=True, **GRAPH),
    ),
}

POSTPROCESSING = {"wire": postprocessing.symmetrize_xp}

METHODS = {
    "Moment matching": (moment_matching.estimate, dict()),
    "Moment matching, reweighted": (
        moment_matching.estimate,
        dict(num_reweighting_iterations=1),
    ),
    "EM": (mle_expectation_maximization.estimate, dict(num_steps=2000)),
    "Gradient ascent (Adam)": (
        mle_gradient_ascent.estimate,
        dict(optimizer="adam", adam_lr=0.01, num_steps=2000),
    ),
    "Gradient ascent (L-BFGS)": (mle_gradient_ascent.estimate, dict()),
    "Fisher scoring": (mle_fisher_scoring.estimate, dict()),
    "Multiplicative update": (
        mle_multiplicative_update.estimate,
        dict(num_steps=2000, fix_method="iter-clip"),
    ),
}

# Estimators without the physicality constraint.
UNCONSTRAINED_METHODS = {
    "Moment matching": (moment_matching._estimate_unphysical, dict()),
    "EM": (
        mle_expectation_maximization.estimate,
        dict(num_steps=2000, enforce_physicality=False),
    ),
    "Multiplicative update": (
        mle_multiplicative_update.estimate,
        dict(num_steps=2000, fix_method="none"),
    ),
}

NO_ABORT = dict(holdout_fraction=0.2, min_steps_before_abort=1_000_000)
TRAJECTORIES = {
    "Gradient ascent (Adam)": (
        mle_gradient_ascent.estimate,
        dict(
            optimizer="adam",
            adam_lr=0.01,
            num_steps=2000,
            checkpointing_interval=5,
            **NO_ABORT,
        ),
        5,
    ),
    "EM": (
        mle_expectation_maximization.estimate,
        dict(num_steps=2000, diagnostic_step_size=5, **NO_ABORT),
        5,
    ),
    "Gradient ascent (L-BFGS)": (
        mle_gradient_ascent.estimate,
        dict(num_steps=300, checkpointing_interval=1, **NO_ABORT),
        1,
    ),
    "Fisher scoring": (
        mle_fisher_scoring.estimate,
        dict(num_steps=30, checkpointing_interval=1, **NO_ABORT),
        1,
    ),
}


def make_dataset(name, size, seed):
    function, kwargs = DATASETS[name]
    return function(num_samples=size, seed=seed, **kwargs)


def runs(methods):
    combinations = [
        (dataset, size, seed, method)
        for dataset in DATASETS
        for size in SIZES
        for seed in range(NUM_SEEDS)
        for method in methods
    ]
    progress = tqdm(combinations)
    for dataset, size, seed, method in progress:
        progress.set_postfix_str(f"{dataset}, {size} samples, {method}")
        function, kwargs = methods[method]
        d = make_dataset(dataset, size, seed)
        start = time.time()
        sigma = function(d.samples, d.measured_modes, **kwargs)
        elapsed = time.time() - start
        if dataset in POSTPROCESSING:
            sigma = POSTPROCESSING[dataset](sigma)
        row = dict(dataset=dataset, size=size, seed=seed, method=method, time=elapsed)
        yield row, d, sigma


def run_evaluation():
    logging.info("Evaluation: fidelity, log-likelihood and time of each estimator")
    rows = []
    for row, d, sigma in runs(METHODS):
        row["fidelity"] = float(gaussian_utils.fidelity(d.sigma, sigma))
        row["ll"] = float(
            log_likelihood_from_samples(sigma, d.samples, d.measured_modes)
        )
        rows.append(row)
        pd.DataFrame(rows).to_csv(RESULTS / "evaluation.csv", index=False)


def run_physicality():
    logging.info("Physicality: how often unconstrained estimates are physical")
    rows = []
    for row, d, sigma in runs(UNCONSTRAINED_METHODS):
        row["physical"] = bool(gaussian_utils.is_physical_cov(sigma))
        rows.append(row)
        pd.DataFrame(rows).to_csv(RESULTS / "physicality.csv", index=False)


def run_trajectories():
    logging.info("Trajectories: fidelity and hold-out log-likelihood along the way")
    rows = []
    for method, (function, kwargs, interval) in tqdm(TRAJECTORIES.items()):
        for seed in range(NUM_SEEDS):
            d = make_dataset("pentagon-single", 1000, seed)
            checkpoints = function(d.samples, d.measured_modes, **kwargs)
            for i, (sigma, ll, holdout_ll) in enumerate(checkpoints):
                rows.append(
                    dict(
                        method=method,
                        seed=seed,
                        step=(i + 1) * interval,
                        fidelity=float(gaussian_utils.fidelity(d.sigma, sigma)),
                        ll=float(ll),
                        holdout_ll=float(holdout_ll),
                    )
                )
    pd.DataFrame(rows).to_csv(RESULTS / "trajectories.csv", index=False)


def set_style():
    mpl.rcParams["axes.prop_cycle"] = plot_colors.CYCLER


def plot_evaluation(df, column="fidelity"):
    set_style()
    methods, datasets = list(METHODS), list(DATASETS)
    fig, axs = plt.subplots(len(SIZES), 1, figsize=(11, 9), sharex=True)
    for ax, size in zip(axs, SIZES):
        for i, method in enumerate(methods):
            color = f"C{i}"
            dark = tuple(0.7 * c for c in mcolors.to_rgb(color))
            for j, dataset in enumerate(datasets):
                selected = df[
                    (df["size"] == size)
                    & (df["method"] == method)
                    & (df["dataset"] == dataset)
                ]
                if column == "fidelity":
                    values = np.maximum(1 - selected[column], 0)
                else:
                    values = np.maximum(selected[column], LL_GAP_FLOOR)
                ax.boxplot(
                    values,
                    positions=[j + 0.75 * ((i + 0.5) / len(methods) - 0.5)],
                    widths=0.55 / len(methods),
                    patch_artist=True,
                    boxprops=dict(facecolor=color, alpha=0.5, edgecolor=color),
                    medianprops=dict(color=dark, linewidth=1.5),
                    whiskerprops=dict(color=color),
                    capprops=dict(color=color),
                    flierprops=dict(
                        marker="o", alpha=0.3, markeredgecolor=color, markersize=5
                    ),
                )
        ax.set_yscale("log")
        if column == "fidelity":
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda error, _: f"{1 - error:g}")
            )
            ax.set_ylim(0.5, 0.00002)
            ax.set_ylabel(f"Fidelity ($K = {size}$)")
        else:
            ax.set_ylim(0.1, LL_GAP_FLOOR / 2)
            ax.set_ylabel(f"Log-likelihood gap per sample ($K = {size}$)")
        ax.set_xticks(range(len(datasets)), datasets)
        ax.grid(axis="y", alpha=0.2)
    handles = [
        Patch(facecolor=f"C{i}", edgecolor=f"C{i}", alpha=0.5, label=method)
        for i, method in enumerate(methods)
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    name = "evaluation" if column == "fidelity" else column
    fig.savefig(RESULTS / f"{name}.png", dpi=150)


def plot_times(df, size=10000):
    set_style()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, method in enumerate(METHODS):
        color = f"C{i}"
        times = df[(df["size"] == size) & (df["method"] == method)]["time"]
        ax.boxplot(
            times,
            positions=[i],
            widths=0.6,
            patch_artist=True,
            boxprops=dict(facecolor=color, alpha=0.5, edgecolor=color),
            medianprops=dict(color=color, linewidth=1.5),
            whiskerprops=dict(color=color),
            capprops=dict(color=color),
            flierprops=dict(marker="o", alpha=0.3, markeredgecolor=color, markersize=5),
        )
    ax.set_yscale("log")
    ax.set_ylabel(f"Run time (s), $K = {size}$")
    ax.set_xticks(range(len(METHODS)), list(METHODS), rotation=33, ha="right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "times.png", dpi=150)


def plot_trajectories(df):
    set_style()
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, method in zip(axs.flat, TRAJECTORIES):
        panel = df[df["method"] == method]
        ll_ax = ax.twinx()
        curves = [
            (ax, 1 - panel["fidelity"], "C2"),
            (ll_ax, panel.groupby("seed")["ll"].transform("max") - panel["ll"], "C0"),
            (
                ll_ax,
                panel.groupby("seed")["holdout_ll"].transform("max")
                - panel["holdout_ll"]
                + 0.01,
                "C1",
            ),
        ]
        for axis, values, color in curves:
            for _, run in values.groupby(panel["seed"]):
                axis.plot(panel.loc[run.index, "step"], run, color=color, alpha=0.1)
            mean = values.groupby(panel["step"]).mean()
            axis.plot(mean.index, mean, color=color, linewidth=1.2)
        ax.set_title(method)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda error, _: f"{1 - error:g}"))
        ax.set_ylim(1, 0.01)
        ax.grid(axis="y", which="both", alpha=0.18, linewidth=0.6)
        ax.set_ylabel("Fidelity")
        ll_ax.set_yscale("log")
        ll_ax.set_ylim(1e-3, 3e4)
        ll_ax.set_ylabel("Log-likelihood gap")
    for ax in axs[1]:
        ax.set_xlabel("Step")
    labels = [
        "Log-likelihood (training set)",
        "Log-likelihood (hold-out set)",
        "Fidelity",
    ]
    handles = [
        Line2D([0], [0], color=color, linewidth=1.8, label=label)
        for color, label in zip(("C0", "C1", "C2"), labels)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(RESULTS / "trajectories.png", dpi=150)


def markdown(table, digits=3):
    table = table.round(digits).reset_index()
    lines = ["| " + " | ".join(str(c) for c in table.columns) + " |"]
    lines.append("|" + " --- |" * len(table.columns))
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.values]
    return "\n".join(lines)


def write_report(minutes):
    evaluation = pd.read_csv(RESULTS / "evaluation.csv")
    physicality = pd.read_csv(RESULTS / "physicality.csv")
    trajectories = pd.read_csv(RESULTS / "trajectories.csv")

    best = evaluation.groupby(["dataset", "size", "seed"])["ll"].transform("max")
    num_samples = evaluation["dataset"].map(
        {name: make_dataset(name, 10, 0).samples[..., 0].size / 10 for name in DATASETS}
    )
    evaluation["ll_gap"] = (best - evaluation["ll"]) / (
        num_samples * evaluation["size"]
    )
    plot_evaluation(evaluation)
    plot_evaluation(evaluation, "ll_gap")
    plot_times(evaluation)
    plot_trajectories(trajectories)

    def per_dataset(values, column):
        return values.pivot_table(
            index=["size", "method"], columns="dataset", values=column, sort=False
        )

    summary = evaluation.groupby(["size", "method"], sort=False).agg(
        fidelity=("fidelity", "mean"),
        ll_gap=("ll_gap", "mean"),
        time=("time", "mean"),
    )
    physicality["physical"] *= 100
    report = f"""# Benchmark results

Generated by `python scripts/benchmark.py`, with {NUM_SEEDS} seeds per configuration.
The full run took {minutes:.1f} minutes.
`size` is the number of samples per measurement setting.
The datasets and metrics are inspired by Roh et al., *Experimental Quantum
Tomography of Multimode Gaussian States*, [arXiv:2603.21380](https://arxiv.org/abs/2603.21380).

## Summary

Average over all datasets. `ll_gap` is the log-likelihood per sample lost
compared to the best estimator on the same data; `time` is in seconds and
includes JIT compilation.

{markdown(summary, 4)}

## Fidelity

{markdown(per_dataset(evaluation, "fidelity"), 4)}

![Fidelity](evaluation.png)

## Log-likelihood gap

Log-likelihood per sample lost compared to the best estimator on the same data.
Gaps below {LL_GAP_FLOOR:g} are not resolved in single precision and are drawn at {LL_GAP_FLOOR:g}.

![Log-likelihood gap](ll_gap.png)

## Time (s)

{markdown(per_dataset(evaluation, "time"), 2)}

![Run times](times.png)

## Physicality

Percentage of physical estimates when the physicality constraint is removed.

{markdown(per_dataset(physicality, "physical"), 0)}

## Convergence

Pentagon graph state, single homodyne, 1000 samples, 20% held out.

![Trajectories](trajectories.png)
"""
    (RESULTS / "README.md").write_text(report)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    RESULTS.mkdir(exist_ok=True)
    start = time.time()
    run_evaluation()
    run_physicality()
    run_trajectories()
    minutes = (time.time() - start) / 60
    write_report(minutes)
    logging.info(f"Done in {minutes:.1f} minutes")
