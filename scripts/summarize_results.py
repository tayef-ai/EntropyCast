"""Summarize EntropyCast experiment artifacts into console and Markdown tables.

Usage:
    python scripts/summarize_results.py outputs/primary_ddos_loit outputs/multi_dos
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

MAIN_VARIANTS = ["conformal_threshold", "cusum_fixed", "cusum_gated_adaptive"]


def _mean_std(series: pd.Series) -> str:
    mean = series.mean()
    std = series.std(ddof=1) if len(series) > 1 else 0.0
    if pd.isna(mean):
        return "NA"
    return f"{mean:.3f} ± {std:.3f}"


def summarize(directory: Path) -> str:
    lines: list[str] = []
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    env = summary.get("environment", {})
    lines.append(f"# {directory.name}")
    lines.append("")
    lines.append(
        f"- Device: `{env.get('selected_device')}` | CUDA available: `{env.get('cuda_available')}` | "
        f"GPU: `{env.get('cuda_device_name')}` | torch `{env.get('torch')}`"
    )
    lines.append(f"- Elapsed: {summary.get('elapsed_seconds', float('nan')):.1f} s")
    split = summary.get("split_summary", {})
    if split:
        parts = []
        for name in ("train", "validation", "calibration", "test"):
            if name in split:
                parts.append(
                    f"{name}: {split[name].get('n_sequences')} seq / "
                    f"{split[name].get('attack_target_windows', 0)} attack-window targets"
                )
        lines.append("- Splits: " + "; ".join(parts))
    lines.append("")

    forecast_path = directory / "forecast_metrics.csv"
    if forecast_path.exists():
        fc = pd.read_csv(forecast_path)
        macro = fc[(fc["scope"] == "all") & (fc["channel"] == "macro")]
        if not macro.empty:
            table = (
                macro.groupby(["model", "target_horizon"])[["mae", "rmse", "r2", "nmae"]]
                .agg(["mean", "std"])
            )
            table.columns = [f"{a}_{b}" for a, b in table.columns]
            table = table.reset_index()
            lines.append("## Forecast accuracy on test (macro over channels, mean ± std over seeds)")
            lines.append("")
            lines.append("| Model | Horizon | MAE | RMSE | R2 | NMAE |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            order = ["persistence", "ridge", "lstm", "transformer", "hybrid"]
            table["_order"] = table["model"].map(lambda m: order.index(m) if m in order else 99)
            for _, row in table.sort_values(["_order", "target_horizon"]).iterrows():
                lines.append(
                    f"| {row['model']} | {int(row['target_horizon'])} | "
                    f"{_mean_std(macro[(macro['model'] == row['model']) & (macro['target_horizon'] == row['target_horizon'])]['mae'])} | "
                    f"{_mean_std(macro[(macro['model'] == row['model']) & (macro['target_horizon'] == row['target_horizon'])]['rmse'])} | "
                    f"{_mean_std(macro[(macro['model'] == row['model']) & (macro['target_horizon'] == row['target_horizon'])]['r2'])} | "
                    f"{_mean_std(macro[(macro['model'] == row['model']) & (macro['target_horizon'] == row['target_horizon'])]['nmae'])} |"
                )
            lines.append("")

    detection_path = directory / "detection_metrics.csv"
    if detection_path.exists():
        det = pd.read_csv(detection_path)
        order = ["persistence", "ridge", "lstm", "transformer", "hybrid"]
        det["_order"] = det["model"].map(lambda m: order.index(m) if m in order else 99)
        lines.append("## Detection: probability-threshold baseline, fixed CUSUM, gated-adaptive CUSUM")
        lines.append("")
        lines.append(
            "| Model | Variant | Precision | Recall | F1 | FPR | Episode recall | FA/hour | Delay (s) | PR-AUC | ROC-AUC |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for model in order:
            for variant in MAIN_VARIANTS:
                part = det[(det["model"] == model) & (det["variant"] == variant)]
                if part.empty:
                    continue
                lines.append(
                    f"| {model} | {variant} | {_mean_std(part['precision'])} | {_mean_std(part['recall'])} | "
                    f"{_mean_std(part['f1'])} | {_mean_std(part['fpr'])} | "
                    f"{_mean_std(part['episode_recall'])} | {_mean_std(part['false_alarms_per_hour'])} | "
                    f"{_mean_std(part['delay_seconds_mean'])} | {_mean_std(part['score_pr_auc'])} | "
                    f"{_mean_std(part['score_roc_auc'])} |"
                )
        lines.append("")

        uni = det[det["variant"].astype(str).str.startswith("cusum_univariate_")]
        if not uni.empty:
            lines.append("## Univariate CUSUM ablations")
            lines.append("")
            lines.append("| Model | Channel | Precision | Recall | F1 | FPR | FA/hour | PR-AUC |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
            for (model, channel), part in uni.groupby(["model", "channel"], sort=False):
                lines.append(
                    f"| {model} | {channel} | {_mean_std(part['precision'])} | {_mean_std(part['recall'])} | "
                    f"{_mean_std(part['f1'])} | {_mean_std(part['fpr'])} | "
                    f"{_mean_std(part['false_alarms_per_hour'])} | {_mean_std(part['score_pr_auc'])} |"
                )
            lines.append("")

        type_cols = [c for c in det.columns if c.startswith("window_recall_type_")]
        if type_cols:
            lines.append("## Per-attack-family window recall (gated-adaptive CUSUM)")
            lines.append("")
            header = " | ".join(c.replace("window_recall_type_", "") for c in type_cols)
            lines.append("| Model | " + header + " |")
            lines.append("|---|" + "---:|" * len(type_cols))
            part = det[det["variant"] == "cusum_gated_adaptive"]
            for model in order:
                mp = part[part["model"] == model]
                if mp.empty:
                    continue
                cells = " | ".join(_mean_std(mp[c]) for c in type_cols)
                lines.append(f"| {model} | {cells} |")
            lines.append("")
            count_cols = [c for c in det.columns if c.startswith("windows_type_")]
            if count_cols:
                counts = ", ".join(
                    f"{c.replace('windows_type_', '')}: {int(det[c].dropna().iloc[0])}"
                    for c in count_cols
                    if not det[c].dropna().empty
                )
                lines.append(f"Attack-family window counts: {counts}")
                lines.append("")

        adaptive = det[det["variant"] == "cusum_gated_adaptive"]
        if not adaptive.empty:
            lines.append("## Selected gated-adaptive CUSUM rows per model/seed")
            lines.append("")
            cols = [
                "model",
                "seed",
                "threshold",
                "cal_location",
                "cal_scale",
                "precision",
                "recall",
                "f1",
                "fpr",
                "episode_recall",
                "detected_attack_episodes",
                "attack_episodes",
                "false_alarms_per_hour",
                "delay_seconds_mean",
                "score_pr_auc",
                "score_roc_auc",
            ]
            cols = [c for c in cols if c in adaptive.columns]
            table = adaptive.sort_values(["_order", "seed"])[cols].round(3)
            lines.append(table.to_string(index=False))
            lines.append("")

    attr_path = directory / "attribution_alarms.csv"
    if attr_path.exists():
        attr = pd.read_csv(attr_path)
        adaptive_attr = attr[attr["variant"] == "cusum_gated_adaptive"]
        if not adaptive_attr.empty:
            lines.append("## Adaptive-CUSUM alarm attribution (top channel counts)")
            lines.append("")
            lines.append("| Model | Side | Top channel | Count | Mean top weight |")
            lines.append("|---|---|---|---:|---:|")
            for (model, side, top), part in adaptive_attr.groupby(["model", "side", "top_channel"]):
                lines.append(
                    f"| {model} | {side} | {top} | {len(part)} | {part['top_weight'].mean():.3f} |"
                )
            lines.append("")

    idqs_path = directory / "idqs_detection_metrics.csv"
    if idqs_path.exists():
        idqs = pd.read_csv(idqs_path)
        lines.append("## IDQS (2026) benign-calibrated comparator")
        lines.append("")
        lines.append("| Variant | Precision | Recall | F1 | FPR | FA/hour | Delay (s) | PR-AUC | ROC-AUC |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for variant in MAIN_VARIANTS:
            part = idqs[idqs["variant"] == variant]
            if part.empty:
                continue
            lines.append(
                f"| {variant} | {_mean_std(part['precision'])} | {_mean_std(part['recall'])} | "
                f"{_mean_std(part['f1'])} | {_mean_std(part['fpr'])} | "
                f"{_mean_std(part['false_alarms_per_hour'])} | "
                f"{_mean_std(part['delay_seconds_mean'])} | {_mean_std(part['score_pr_auc'])} | "
                f"{_mean_std(part['score_roc_auc'])} |"
            )
        lines.append("")
        idqs_fc_path = directory / "idqs_forecast_metrics.csv"
        if idqs_fc_path.exists():
            idqs_fc = pd.read_csv(idqs_fc_path)
            test_fc = idqs_fc[(idqs_fc["split"] == "test") & (idqs_fc["scope"] == "all")]
            if not test_fc.empty:
                lines.append("RTP-QoS test-slot forecast accuracy (mean \u00b1 std over seeds):")
                lines.append("")
                lines.append("| MAE | RMSE | R2 | N-SMAPE (%) | Persistence MAE | Persistence R2 |")
                lines.append("|---:|---:|---:|---:|---:|---:|")
                lines.append(
                    f"| {_mean_std(test_fc['mae'])} | {_mean_std(test_fc['rmse'])} | "
                    f"{_mean_std(test_fc['r2'])} | {_mean_std(test_fc['nsmape'])} | "
                    f"{_mean_std(test_fc['persistence_mae'])} | "
                    f"{_mean_std(test_fc['persistence_r2'])} |"
                )
                lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    text = "\n\n---\n\n".join(summarize(directory) for directory in args.directories)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
