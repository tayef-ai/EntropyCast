"""Build the publication-oriented EntropyCast notebook from final artifacts.

The original ``entropyCast.ipynb`` and ``DDoS_Tayef.pdf`` are left untouched.
This script writes ``entropyCast_publication.ipynb`` with narrative, protocol
tables, result tables and links to reproducible figures/artifacts.

Usage:
    python scripts/build_publication_notebook.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_ORDER = ["persistence", "ridge", "lstm", "transformer", "hybrid"]
MAIN_VARIANTS = ["conformal_threshold", "cusum_fixed", "cusum_gated_adaptive"]


def md(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip("\n").splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    }


def mean_std(series: pd.Series, digits: int = 3) -> str:
    series = pd.to_numeric(series, errors="coerce").dropna()
    if series.empty:
        return "NA"
    mean = series.mean()
    std = series.std(ddof=1) if len(series) > 1 else 0.0
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def html_table(df: pd.DataFrame, index: bool = False) -> str:
    return df.to_html(index=index, border=0, escape=False, classes="dataframe")


def load_experiment(directory: Path) -> dict:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    return {
        "dir": directory,
        "summary": summary,
        "det": pd.read_csv(directory / "detection_metrics.csv"),
        "fc": pd.read_csv(directory / "forecast_metrics.csv"),
        "runs": pd.read_csv(directory / "runs.csv"),
        "attr": pd.read_csv(directory / "attribution_alarms.csv"),
    }


def split_table(inspect_path: Path) -> pd.DataFrame:
    inspect = json.loads(inspect_path.read_text(encoding="utf-8"))
    rows = []
    for name in ["train", "validation", "calibration", "test"]:
        item = inspect["splits"][name]
        rows.append(
            {
                "Split": name,
                "Sequences": item["n_sequences"],
                "First target": item["first_target_timestamp"].replace("T", " "),
                "Last target": item["last_target_timestamp"].replace("T", " "),
                "Attack windows (h=0)": item["attack_windows_h0"],
                "Episodes": len(item["attack_episodes"]),
            }
        )
    return pd.DataFrame(rows)


def forecast_table(exp: dict) -> pd.DataFrame:
    fc = exp["fc"]
    macro = fc[(fc["scope"] == "all") & (fc["channel"] == "macro")]
    rows = []
    for model in MODEL_ORDER:
        row = {"Model": model}
        for horizon in (0, 1, 2):
            part = macro[(macro["model"] == model) & (macro["target_horizon"] == horizon)]
            row[f"MAE h={horizon}"] = mean_std(part["mae"])
        part0 = macro[(macro["model"] == model) & (macro["target_horizon"] == 0)]
        row["RMSE h=0"] = mean_std(part0["rmse"])
        row["R² h=0"] = mean_std(part0["r2"])
        row["NMAE h=0"] = mean_std(part0["nmae"])
        rows.append(row)
    return pd.DataFrame(rows)


def detection_table(exp: dict) -> pd.DataFrame:
    det = exp["det"]
    rows = []
    for model in MODEL_ORDER:
        for variant in MAIN_VARIANTS:
            part = det[(det["model"] == model) & (det["variant"] == variant)]
            if part.empty:
                continue
            rows.append(
                {
                    "Model": model,
                    "Variant": variant,
                    "Precision": mean_std(part["precision"]),
                    "Recall": mean_std(part["recall"]),
                    "F1": mean_std(part["f1"]),
                    "FPR": mean_std(part["fpr"]),
                    "FA/hour": mean_std(part["false_alarms_per_hour"]),
                    "Episode recall": mean_std(part["episode_recall"]),
                    "Delay (s)": mean_std(part["delay_seconds_mean"], 1),
                    "PR-AUC": mean_std(part["score_pr_auc"]),
                    "ROC-AUC": mean_std(part["score_roc_auc"]),
                }
            )
    return pd.DataFrame(rows)


def attack_family_table(exp: dict) -> pd.DataFrame:
    det = exp["det"]
    adaptive = det[det["variant"] == "cusum_gated_adaptive"]
    cols = [c for c in adaptive.columns if c.startswith("window_recall_type_")]
    rows = []
    for model in MODEL_ORDER:
        part = adaptive[adaptive["model"] == model]
        row = {"Model": model}
        for col in cols:
            label = col.replace("window_recall_type_", "").replace("dos_", "")
            row[label] = mean_std(part[col])
        rows.append(row)
    if rows:
        counts = ", ".join(
            f"{c.replace('window_recall_type_', '').replace('dos_', '')}: {int(det[c].dropna().iloc[0])}"
            for c in cols
            if not det[c].dropna().empty
        )
        rows.append({"Model": "attack windows", **{k: "" for k in rows[0] if k != "Model"}})
        rows[-1]["Model"] = f"counts ({counts})"
    return pd.DataFrame(rows)


def ablation_table(exp: dict) -> pd.DataFrame:
    det = exp["det"]
    adaptive = det[det["variant"] == "cusum_gated_adaptive"].groupby("model")["f1"].mean()
    uni = det[det["variant"].astype(str).str.startswith("cusum_univariate_")]
    uni_mean = uni.groupby(["model", "channel"])["f1"].mean()
    rows = []
    for model in MODEL_ORDER:
        best_idx = uni_mean.loc[model].idxmax()
        rows.append(
            {
                "Model": model,
                "Joint adaptive F1": mean_std(det[(det["variant"] == "cusum_gated_adaptive") & (det["model"] == model)]["f1"]),
                "Best single channel": best_idx,
                "Best single-channel F1": mean_std(uni[(uni["model"] == model) & (uni["channel"] == best_idx)]["f1"]),
            }
        )
    return pd.DataFrame(rows)


def attribution_table(exp: dict) -> pd.DataFrame:
    attr = exp["attr"]
    adaptive = attr[attr["variant"] == "cusum_gated_adaptive"]
    rows = []
    for model in MODEL_ORDER:
        part = adaptive[adaptive["model"] == model]
        if part.empty:
            continue
        counts = part["top_channel"].value_counts()
        top = counts.index[0]
        rows.append(
            {
                "Model": model,
                "Adaptive alarms": len(part),
                "High arm": int((part["side"] == "high").sum()),
                "Low arm": int((part["side"] == "low").sum()),
                "Most frequent top channel": top,
                "Share": f"{counts.iloc[0] / len(part):.1%}",
            }
        )
    return pd.DataFrame(rows)


def write_notebook(primary: dict, multi: dict, output: Path) -> None:
    p_sum, m_sum = primary["summary"], multi["summary"]
    p_env, m_env = p_sum["environment"], m_sum["environment"]
    p_det, m_det = primary["det"], multi["det"]
    p_prev = float(p_det.iloc[0]["attack_prevalence"])
    m_prev = float(m_det.iloc[0]["attack_prevalence"])
    p_best = p_det[p_det["variant"] == "cusum_gated_adaptive"].groupby("model")["f1"].mean().idxmax()
    p_best_f1 = p_det[(p_det["variant"] == "cusum_gated_adaptive") & (p_det["model"] == p_best)]["f1"].mean()
    m_best = m_det[m_det["variant"] == "cusum_gated_adaptive"].groupby("model")["f1"].mean().idxmax()
    m_best_f1 = m_det[(m_det["variant"] == "cusum_gated_adaptive") & (m_det["model"] == m_best)]["f1"].mean()
    p_best_row = p_det[(p_det["variant"] == "cusum_gated_adaptive") & (p_det["model"] == p_best)]
    m_best_row = m_det[(m_det["variant"] == "cusum_gated_adaptive") & (m_det["model"] == m_best)]
    p_fixed_best = p_det[p_det["variant"] == "cusum_fixed"].groupby("model")["f1"].mean().max()
    m_fixed_best = m_det[m_det["variant"] == "cusum_fixed"].groupby("model")["f1"].mean().max()
    p_conformal_best = p_det[p_det["variant"] == "conformal_threshold"].groupby("model")["f1"].mean().max()
    m_conformal_best = m_det[m_det["variant"] == "conformal_threshold"].groupby("model")["f1"].mean().max()
    p_uni_best = p_det[p_det["variant"].astype(str).str.startswith("cusum_univariate_")].groupby(["model", "channel"])["f1"].mean().max()
    m_uni_best = m_det[m_det["variant"].astype(str).str.startswith("cusum_univariate_")].groupby(["model", "channel"])["f1"].mean().max()

    cells = [
        md(
            f"""
# EntropyCast: calibrated multivariate entropy forecasting and sequential DDoS detection

**Revised, reproducibility-oriented notebook.** The original prototype files (`entropyCast.ipynb` and `DDoS_Tayef.pdf`) are preserved unchanged. This notebook reports the full-protocol Kaggle experiment executed through the package CLI and final artifacts committed under `outputs/`.

> **Device disclosure.** The full protocol completed on **Kaggle GPU** (`{p_env['selected_device']}`, {p_env.get('cuda_device_name', 'GPU')}, CUDA `{p_env.get('torch_cuda', '')}`, PyTorch `{p_env['torch']}`, CUDA available: `{p_env['cuda_available']}`). A CPU fallback run with the identical embedded package snapshot (`https://www.kaggle.com/code/tayefshahriar/entropycast-full-cpu-fallback`) also completed earlier and is archived under `outputs/cpu_fallback/` for provenance; the results reported here are the GPU run.
"""
        ),
        md(
            f"""
## Abstract

We evaluate whether short-horizon forecasts of five flow-metadata Shannon entropies can support sequential DDoS alarm detection under a strictly leak-free protocol. On BCCC-CIC-IDS2017 Friday traffic with the DDoS-LOIT episode, the best gated-adaptive two-sided CUSUM detector ({p_best}) reaches mean test **F1 = {p_best_f1:.3f}** (precision {mean_std(p_best_row['precision'])}, recall {mean_std(p_best_row['recall'])}, false alarms {mean_std(p_best_row['false_alarms_per_hour'])}/h) across three seeds. On a harder cross-day Wednesday stream containing four DoS families, the best adaptive detector ({m_best}) reaches only **F1 = {m_best_f1:.3f}** at {mean_std(m_best_row['false_alarms_per_hour'])} false alarms/h; attack prevalence is {m_prev:.1%}, so this is far below the trivial always-alarm F1 of {2*m_prev/(1+m_prev):.3f}. Hulk is detected moderately well, but Slowloris, SlowHTTPTest, and GoldenEye are largely missed. Simple ridge regression is the strongest forecaster; deeper models do not improve forecast accuracy. The results support the leak-free evaluation framework and the primary-episode detector, but they do **not** support a general claim of multi-family DDoS detection.
"""
        ),
        md(
            """
## 1. Problems in the original prototype and how this revision addresses them

| Prototype issue | Consequence | Revision |
|---|---|---|
| Optuna tuned on the test split | Test set influenced model selection | Hyperparameters fixed in YAML; training split fits parameters, validation split early-stops |
| Test split used for validation/checkpoints | Early stopping saw test data | Chronological train → validation → calibration → test with 15-minute embargo gaps |
| Detection threshold computed from test errors | Threshold depended on test labels | Residual scales, CUSUM baseline, and thresholds fitted on benign calibration split only |
| Forecast error only | No detection assessment | Window/episode precision, recall, F1, FPR, false alarms/hour, delay, PR-AUC, ROC-AUC |
| Unfair univariate ARIMA comparison | Baselines received different inputs | All forecasters consume the same five-channel input and emit the same three-horizon output |
| SHAP described but not computed | Unsupported explainability claim | No SHAP claim; label-free residual attribution is computed and reported as an alarm diagnostic |
| Metadata-poor alternative dataset | IP/port entropy impossible | Raw BCCC-CIC-IDS2017 flow release with timestamps, IPs, ports, labels |
"""
        ),
        md(
            """
## 2. Data and chronological protocol

Dataset: `bcccdatasets/network-intrusion-detection` (BCCC-CIC-IDS2017), 10-second windows, channels `src_ip`, `dst_ip`, `src_port`, `dst_port`, `src_dst_pair`. Test labels are used only for metrics. The local test suite includes a relabeling test confirming that setting all test labels to benign leaves calibration, thresholds, scores, and alarms unchanged.

### Primary split — Friday DDoS-LOIT
"""
        ),
        md(html_table(split_table(ROOT / "outputs" / "inspect_primary.json"))),
        md(
            """
Train/validation/calibration use `friday_benign.csv`; the test stream merges Friday benign background and `ddos_loit.csv` chronologically. There is one test attack episode.
"""
        ),
        md(
            """
### Secondary split — Wednesday multi-DoS (cross-day)

Train/validation: Monday benign. Calibration: early Wednesday benign. Test: contiguous Wednesday stream merging benign background with `dos_slowloris.csv`, `dos_slowhttptest.csv`, `dos_hulk.csv`, and `dos_golden_eye.csv`.
"""
        ),
        md(html_table(split_table(ROOT / "outputs" / "inspect_multi.json"))),
        md(
            """
The secondary test has 539 attack-window targets in six merged attack episodes across four attack families (Slowloris, SlowHTTPTest, Hulk, GoldenEye). Attack prevalence is high because the test stream deliberately concatenates the four DoS captures with the benign background.
"""
        ),
        md(
            r"""
## 3. Method

**Entropy channels.** For each 10 s window, Shannon entropy in bits is computed for source IP, destination IP, source port, destination port, and source–destination IP pair. Empty windows stay on the regular grid and are forward-filled from the past only for at most 6 windows.

**Forecasters.** Persistence, ridge, LSTM, transformer, and a CNN–LSTM–attention hybrid consume the same 10-window sequence and predict all five channels for horizons 1–3 (three 10 s steps ahead). Means and standard deviations are reported over seeds 42, 43, 44.

**Calibration.** For horizon \(h\) and channel \(c\), \(q_{h,c}\) is the 0.95 quantile of absolute benign-calibration residuals. Normalised residuals are \(z_{t,h,c}=|r_{t,h,c}|/q_{h,c}\); the joint score is \(s_t=\max_c z_{t,0,c}\). A block-conformal threshold baseline (`conformal_threshold`) is also evaluated.

**Two-sided CUSUM.** With calibration median \(\mu_0\), MAD-based scale \(\sigma_0\), slack \(k=0.5\sigma_0\):

\[
S^+_t=\max(0,S^+_{t-1}+s_t-(\mu_0+k)),\qquad
S^-_t=\max(0,S^-_{t-1}+(\mu_0-k)-s_t).
\]

The threshold \(h\) is calibrated from moving-block bootstrap simulated calibration streams to target 0.5 false alarms/hour, not tuned on test.

**Gated adaptation.** The proposed variant (`cusum_gated_adaptive`) updates the baseline median/scale with EWMA \(\gamma=0.02\) only after 20 quiet windows below \(0.25h\) with no recent alarm; alarms freeze/reset adaptation. `cusum_fixed` is the matched fixed-baseline ablation.

**Attribution.** At each alarm, the average normalised channel residual over the last five windows identifies the top contributing channel. This is a diagnostic, not a causal explanation. In the CSV artifacts the columns `weight_*` store these mean normalised residuals, not probability weights summing to one.
"""
        ),
        md(
            f"""
## 4. Reproducibility and runtime

Commands used by the Kaggle notebook (identical locally and on Kaggle):

```bash
python -m entropycast.cli run --config configs/bccc_ddos_loit.yaml --data-root <DATA_ROOT> --output outputs/primary_ddos_loit
python -m entropycast.cli run --config configs/bccc_multi_dos.yaml --data-root <DATA_ROOT> --output outputs/multi_dos
```

Both runs used all five models, three seeds, 30 maximum epochs with early stopping, and all five univariate CUSUM ablations. Each experiment produced 120 detection rows (5 models × 3 seeds × 8 variants).

| Experiment | Device | GPU | PyTorch | CUDA | CPUs | Elapsed (s) | Sum of model fit times (s) | Test sequences |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Primary Friday DDoS-LOIT | {p_env['selected_device']} | {p_env.get('cuda_device_name', 'GPU')} | {p_env['torch']} | {p_env.get('torch_cuda', '')} | {p_env['cpu_count']} | {p_sum['elapsed_seconds']:.1f} | {primary['runs']['fit_seconds'].sum():.1f} | {p_sum['split_summary']['test']['n_sequences']} |
| Secondary Wednesday multi-DoS | {m_env['selected_device']} | {m_env.get('cuda_device_name', 'GPU')} | {m_env['torch']} | {m_env.get('torch_cuda', '')} | {m_env['cpu_count']} | {m_sum['elapsed_seconds']:.1f} | {multi['runs']['fit_seconds'].sum():.1f} | {m_sum['split_summary']['test']['n_sequences']} |

The reported results are from the Kaggle GPU run (`tayefshahriar/entropycast-gpu-results`, Tesla T4). A CPU fallback run (`tayefshahriar/entropycast-full-cpu-fallback`) completed earlier with the same snapshot and commands; its artifacts are archived under `outputs/cpu_fallback/` and differ only in low-order digits.
"""
        ),
        md(
            """
## 5. Results

### 5.1 Forecast accuracy

Macro-over-channel test metrics are shown as mean ± std over seeds. `NMAE` is MAE divided by the target standard deviation.
"""
        ),
        md("**Primary — Friday DDoS-LOIT**"),
        md(html_table(forecast_table(primary))),
        md("**Secondary — Wednesday multi-DoS**"),
        md(html_table(forecast_table(multi))),
        md(
            r"""
![One-step forecast error](figures/forecast_mae_h0.png)

Ridge is the strongest or near-strongest forecaster on both streams, and error rises with horizon. Deep sequence models do not beat the simple baselines: on the primary stream ridge reaches \(R^2=0.277\) at horizon 0 versus persistence \(0.259\), transformer \(0.051\), LSTM \(0.092\), and hybrid \(-0.018\). On the secondary stream all \(R^2\) values are low (\(0.062\)–\(0.120\) for neural/ridge models, negative for persistence).
"""
        ),
        md(
            """
### 5.2 Sequential detection: primary episode

Variants: `conformal_threshold` is the block-conformal single-threshold reference; `cusum_fixed` is fixed-baseline two-sided CUSUM; `cusum_gated_adaptive` is the proposed gated adaptation. False alarms/hour is computed from merged false-alarm episodes.
"""
        ),
        md(html_table(detection_table(primary))),
        md(
            f"""
![Primary detection](figures/detection_f1_fahr.png)

On the primary stream the sequential CUSUM rule is clearly better than the single-threshold baseline (best F1 {p_fixed_best:.3f} fixed, {p_best_f1:.3f} adaptive, versus {p_conformal_best:.3f} for the conformal threshold). The strongest adaptive result is {p_best}: F1 {p_best_f1:.3f}, recall {mean_std(p_best_row['recall'])}, precision {mean_std(p_best_row['precision'])}, FPR {mean_std(p_best_row['fpr'])}, delay {mean_std(p_best_row['delay_seconds_mean'], 1)} s, and episode recall {mean_std(p_best_row['episode_recall'])}. However, gated adaptation does **not** improve over fixed CUSUM on this stream: its mean F1 is lower for every model, and it increases false alarms per hour for most models (for example hybrid {p_det[(p_det['model']=='hybrid') & (p_det['variant']=='cusum_gated_adaptive')]['false_alarms_per_hour'].mean():.2f} vs {p_det[(p_det['model']=='hybrid') & (p_det['variant']=='cusum_fixed')]['false_alarms_per_hour'].mean():.2f}/h). Observed false alarms exceed the 0.5/h calibration target under test-stream shift.
"""
        ),
        md(
            """
### 5.3 Sequential detection: Wednesday multi-DoS (cross-day)

"""
        ),
        md(html_table(detection_table(multi))),
        md(
            f"""
![Multi-DoS detection](figures/detection_f1_fahr.png)

Cross-day multi-DoS detection is weak. The best adaptive F1 is only {m_best_f1:.3f} ({m_best}), and every model misses most attack windows. Because attack prevalence is {m_prev:.1%}, an always-alarm rule would achieve F1 {2*m_prev/(1+m_prev):.3f}; all reported F1 values are far below that trivial baseline, so the detectors buy high precision by remaining quiet and missing most attacks. PR-AUC values around 0.77–0.82 are only slightly above the {m_prev:.3f} prevalence baseline, and ROC-AUC values of 0.45–0.54 confirm weak ranking. Unlike the primary stream, gated adaptation modestly improves mean F1 over fixed CUSUM for every model (best fixed F1 {m_fixed_best:.3f} vs best adaptive {m_best_f1:.3f}), but the absolute improvement is small and false alarms increase for most models.
"""
        ),
        md(
            """
### 5.4 Per-attack-family recall (gated-adaptive CUSUM)

The detector behaves very differently across attack families: Hulk is detected moderately well, while Slowloris is missed completely, SlowHTTPTest almost completely, and GoldenEye only at low recall. Thus a single benign-calibrated residual detector does not transfer uniformly across DoS mechanisms.
"""
        ),
        md(html_table(attack_family_table(multi))),
        md("![Attack family recall](figures/secondary_attack_family_recall.png)"),
        md(
            f"""
### 5.5 Ablations: joint multivariate score vs single entropy channels

The joint five-channel score is **not** uniformly superior. In the primary experiment the best single-channel CUSUM reaches F1 {p_uni_best:.3f}, exceeding the joint adaptive result for several models; in the multi-DoS experiment the joint adaptive score ({m_best_f1:.3f}) beats the best single-channel CUSUM ({m_uni_best:.3f}) for the best model, but both remain low.
"""
        ),
        md("**Primary — joint vs best single-channel CUSUM**"),
        md(html_table(ablation_table(primary))),
        md("**Secondary — joint vs best single-channel CUSUM**"),
        md(html_table(ablation_table(multi))),
        md("![Joint vs univariate](figures/joint_vs_univariate_f1.png)"),
        md(
            """
### 5.6 Label-free alarm attribution

Most adaptive alarms fire on the upper arm; the lower (collapse-of-residual) arm is rarely triggered. Attribution is dominated by the source–destination pair channel, with source/destination port channels next; this is consistent with the pair channel carrying much of the multivariate signal, but attribution is descriptive and not ground-truth causal evidence.
"""
        ),
        md("**Primary attribution summary**"),
        md(html_table(attribution_table(primary))),
        md("**Secondary attribution summary**"),
        md(html_table(attribution_table(multi))),
        md(
            """
### 5.7 Example trajectories (hybrid, seed 42)
"""
        ),
        md("**Primary forecast example**"),
        md("![Primary forecast example](outputs/primary_ddos_loit/plots/forecast_example.png)"),
        md("**Primary detection example**"),
        md("![Primary detection example](outputs/primary_ddos_loit/plots/detection_example.png)"),
        md("**Secondary forecast example**"),
        md("![Secondary forecast example](outputs/multi_dos/plots/forecast_example.png)"),
        md("**Secondary detection example**"),
        md("![Secondary detection example](outputs/multi_dos/plots/detection_example.png)"),
        md(
            f"""
## 6. Limitations and honest scope

1. **Single primary episode.** Primary test data contain one DDoS-LOIT episode. Perfect episode recall (1.0) is not evidence of general DDoS detection.
2. **Weak multi-family generalization.** The cross-day Wednesday experiment shows low recall and low F1, with Slowloris completely missed. High precision is achieved mainly by predicting alarms sparingly.
3. **Prevalence-skewed metrics.** Secondary attack prevalence is {m_prev:.1%}; F1 and PR-AUC must be read against the always-alarm F1 ({2*m_prev/(1+m_prev):.3f}) and prevalence baseline ({m_prev:.3f}), not in isolation.
4. **False-alarm calibration mismatch.** Observed false alarms exceed the 0.5/hour target in the primary stream and vary across models; block-bootstrap calibration on a benign segment is not a guarantee under distribution shift.
5. **Gated adaptation is not consistently beneficial.** It slightly helps F1 on the cross-day multi-DoS stream but hurts F1 and often increases false alarms on the primary stream.
6. **Simple forecasters are competitive.** Ridge is as good as or better than LSTM/transformer/hybrid models on this small, noisy entropy series; deeper architectures are not justified by forecast accuracy alone.
7. **Joint score is not uniformly best.** Single-channel CUSUMs can match or exceed the joint score for some models and attack families.
8. **Device scope.** Reported numbers were produced on Kaggle GPU (Tesla T4, CUDA). A CPU fallback run with the same snapshot also completed and differs only in low-order digits. No claim of journal acceptance is made.
9. **Attribution is not explanation.** The top channel is a residual diagnostic, not SHAP or a causal claim.
"""
        ),
        md(
            """
## 7. Artifacts

- `outputs/primary_ddos_loit/` and `outputs/multi_dos/`: summaries, config snapshots, forecast/detection metrics, seed aggregates, attribution rows, runs, arrays, and example plots (GPU run).
- `outputs/cpu_fallback/`: archived artifacts from the CPU fallback run with the same snapshot.
- `figures/`: summary figures generated by `scripts/make_publication_figures.py`.
- `scripts/summarize_results.py`: regenerates detailed tables from artifacts.
- `scripts/build_publication_notebook.py`: regenerates this notebook.
- `scripts/build_kaggle_notebook.py`: generates the self-contained Kaggle GPU/CPU notebook with embedded package snapshot.
- Original `entropyCast.ipynb` and `DDoS_Tayef.pdf` are unchanged.
"""
        ),
        code(
            """
# Optional reproducibility check when run inside the repository root.
from pathlib import Path
import json, pandas as pd

for name in ("primary_ddos_loit", "multi_dos"):
    p = Path("outputs") / name
    summary = json.loads((p / "summary.json").read_text())
    det = pd.read_csv(p / "detection_metrics.csv")
    print(name, "| device:", summary["environment"]["selected_device"],
          "| rows:", len(det), "| variants:", det["variant"].nunique())
"""
        ),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    output.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "entropyCast_publication.ipynb")
    args = parser.parse_args()
    primary = load_experiment(args.results_root / "primary_ddos_loit")
    multi = load_experiment(args.results_root / "multi_dos")
    write_notebook(primary, multi, args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
