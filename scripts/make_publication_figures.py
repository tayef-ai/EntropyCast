"""Generate publication-oriented summary figures from EntropyCast artifacts.

Usage:
    python scripts/make_publication_figures.py --results-root outputs --output figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_ORDER = ["persistence", "ridge", "lstm", "transformer", "hybrid"]
VARIANT_ORDER = ["conformal_threshold", "cusum_fixed", "cusum_gated_adaptive"]
VARIANT_LABELS = {
    "conformal_threshold": "Block conformal",
    "cusum_fixed": "Fixed CUSUM",
    "cusum_gated_adaptive": "Gated-adaptive CUSUM",
}
VARIANT_COLORS = {
    "conformal_threshold": "#8c8c8c",
    "cusum_fixed": "#3b7ea1",
    "cusum_gated_adaptive": "#d1495b",
}


def _agg(df: pd.DataFrame, group: list[str], metric: str) -> pd.DataFrame:
    out = df.groupby(group)[metric].agg(["mean", "std"]).reset_index()
    return out


def figure_forecast(results: dict[str, Path], output: Path) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(6.2 * len(results), 4.2), sharey=False)
    if len(results) == 1:
        axes = [axes]
    for ax, (name, directory) in zip(axes, results.items()):
        fc = pd.read_csv(directory / "forecast_metrics.csv")
        macro = fc[(fc["scope"] == "all") & (fc["channel"] == "macro") & (fc["target_horizon"] == 0)]
        ag = _agg(macro, ["model"], "mae")
        ag["model"] = pd.Categorical(ag["model"], categories=MODEL_ORDER, ordered=True)
        ag = ag.sort_values("model")
        x = np.arange(len(ag))
        ax.bar(x, ag["mean"], yerr=ag["std"].fillna(0), capsize=3, color="#3b7ea1", alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(ag["model"], rotation=20)
        ax.set_ylabel("Macro MAE at horizon 0 (bits)")
        ax.set_title(name.replace("_", " "))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle("One-step entropy forecast error on test stream (mean ± std over 3 seeds)", y=1.02)
    fig.tight_layout()
    fig.savefig(output / "forecast_mae_h0.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figure_detection(results: dict[str, Path], output: Path) -> None:
    fig, axes = plt.subplots(len(results), 2, figsize=(12.2, 4.1 * len(results)))
    if len(results) == 1:
        axes = np.asarray([axes])
    for row, (name, directory) in enumerate(results.items()):
        det = pd.read_csv(directory / "detection_metrics.csv")
        for col, (metric, ylabel) in enumerate([("f1", "Window F1"), ("false_alarms_per_hour", "False alarms / hour")]):
            ax = axes[row, col]
            width = 0.26
            for j, variant in enumerate(VARIANT_ORDER):
                part = det[det["variant"] == variant]
                ag = _agg(part, ["model"], metric)
                ag["model"] = pd.Categorical(ag["model"], categories=MODEL_ORDER, ordered=True)
                ag = ag.sort_values("model")
                x = np.arange(len(ag)) + (j - 1) * width
                ax.bar(
                    x, ag["mean"], width=width, yerr=ag["std"].fillna(0), capsize=2,
                    label=VARIANT_LABELS[variant], color=VARIANT_COLORS[variant], alpha=0.9,
                )
            ax.set_xticks(np.arange(len(MODEL_ORDER)))
            ax.set_xticklabels(MODEL_ORDER, rotation=20)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{name.replace('_', ' ')} — {ylabel}")
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "detection_f1_fahr.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figure_attack_types(results: dict[str, Path], output: Path) -> None:
    if "multi_dos" not in results:
        return
    det = pd.read_csv(results["multi_dos"] / "detection_metrics.csv")
    adaptive = det[det["variant"] == "cusum_gated_adaptive"]
    type_cols = [c for c in adaptive.columns if c.startswith("window_recall_type_")]
    labels = [c.replace("window_recall_type_", "").replace("dos_", "") for c in type_cols]
    means = (
        adaptive.groupby("model")[type_cols].mean().reindex(MODEL_ORDER)
    )
    seed_std = adaptive.groupby(["model", "seed"])[type_cols].mean().groupby("model").std().reindex(MODEL_ORDER)
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    n_models = len(MODEL_ORDER)
    n_types = len(type_cols)
    width = 0.8 / n_models
    x = np.arange(n_types)
    colors = ["#8c8c8c", "#3b7ea1", "#2a9d8f", "#e9c46a", "#d1495b"]
    for i, model in enumerate(MODEL_ORDER):
        ax.bar(
            x + (i - (n_models - 1) / 2) * width,
            means.loc[model].values,
            width=width,
            yerr=seed_std.loc[model].fillna(0).values,
            capsize=2,
            label=model,
            color=colors[i % len(colors)],
            alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Window recall (adaptive CUSUM)")
    ax.set_title("Wednesday multi-DoS: per-attack-family window recall (mean ± std over 3 seeds)")
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, ncol=5, loc="upper right")
    fig.tight_layout()
    fig.savefig(output / "secondary_attack_family_recall.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figure_joint_vs_univariate(results: dict[str, Path], output: Path) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(6.4 * len(results), 4.2), sharey=True)
    if len(results) == 1:
        axes = [axes]
    for ax, (name, directory) in zip(axes, results.items()):
        det = pd.read_csv(directory / "detection_metrics.csv")
        adaptive = det[det["variant"] == "cusum_gated_adaptive"].groupby("model")["f1"].mean()
        uni = (
            det[det["variant"].astype(str).str.startswith("cusum_univariate_")]
            .groupby(["model", "channel"])["f1"].mean()
            .groupby(level=0).max()
        )
        x = np.arange(len(MODEL_ORDER))
        ax.bar(x - 0.18, adaptive.reindex(MODEL_ORDER).values, width=0.36, label="Joint gated-adaptive", color="#d1495b")
        ax.bar(x + 0.18, uni.reindex(MODEL_ORDER).values, width=0.36, label="Best single-channel CUSUM", color="#2a9d8f")
        ax.set_xticks(x)
        ax.set_xticklabels(MODEL_ORDER, rotation=20)
        ax.set_ylabel("Mean test F1 over 3 seeds")
        ax.set_title(name.replace("_", " "))
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8)
    fig.suptitle("Joint multivariate score vs best univariate channel ablation", y=1.02)
    fig.tight_layout()
    fig.savefig(output / "joint_vs_univariate_f1.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    results = {
        "primary_ddos_loit": args.results_root / "primary_ddos_loit",
        "multi_dos": args.results_root / "multi_dos",
    }
    results = {k: v for k, v in results.items() if (v / "detection_metrics.csv").exists()}
    if not results:
        raise SystemExit("No result directories with detection_metrics.csv found")
    args.output.mkdir(parents=True, exist_ok=True)
    figure_forecast(results, args.output)
    figure_detection(results, args.output)
    figure_attack_types(results, args.output)
    figure_joint_vs_univariate(results, args.output)
    print("Wrote figures to", args.output)


if __name__ == "__main__":
    main()
