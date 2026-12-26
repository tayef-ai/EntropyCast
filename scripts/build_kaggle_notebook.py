"""Build a self-contained Kaggle notebook that runs the GPU experiments.

The notebook embeds an LZMA-compressed snapshot of ``src/entropycast`` and the
YAML configurations, extracts it under ``/kaggle/working``, and invokes the same
CLI used locally.  This keeps the Kaggle run reproducible from the repository
without hiding pipeline logic in notebook-only code.

Usage:
    python scripts/build_kaggle_notebook.py --output kaggle/entropycast_gpu_experiment.ipynb
    python scripts/build_kaggle_notebook.py --b64-only > repo_snapshot.b64
"""

from __future__ import annotations

import argparse
import base64
import json
import lzma
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_FILES = [
    "pyproject.toml",
    "requirements.txt",
    "configs/bccc_ddos_loit.yaml",
    "configs/bccc_multi_dos.yaml",
    "src/entropycast/__init__.py",
    "src/entropycast/config.py",
    "src/entropycast/data.py",
    "src/entropycast/calibration.py",
    "src/entropycast/detection.py",
    "src/entropycast/metrics.py",
    "src/entropycast/models.py",
    "src/entropycast/evaluation.py",
    "src/entropycast/cli.py",
]


def snapshot_blob() -> bytes:
    chunks = []
    for rel in sorted(SNAPSHOT_FILES):
        path = ROOT / rel
        if not path.exists():
            continue
        chunks.append(rel.encode("utf-8") + b"\n" + path.read_bytes())
    payload = b"\n<<<ENTROPYCAST_FILE>>>\n".join(chunks)
    return lzma.compress(payload, preset=9)


def snapshot_b64() -> str:
    return base64.b64encode(snapshot_blob()).decode("ascii")


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip("\n").splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": textwrap.dedent(source).strip("\n").splitlines(keepends=True),
    }


def build_notebook() -> dict:
    b64 = snapshot_b64()

    cells = [
        md(
            """
            # EntropyCast: calibrated multivariate entropy forecasting and sequential DDoS detection

            GPU experiment on **BCCC-CIC-IDS2017** (raw flow metadata: timestamps, source/destination IPs and ports, labels).

            This notebook runs two pre-registered-style experiments without test-set tuning:

            1. **Primary — Friday DDoS-LOIT.** Chronological benign train/validation/calibration windows, then a single test stream containing Friday benign traffic and the DDoS-LOIT episode.
            2. **Secondary — Wednesday multi-DoS.** Train/validate on Monday benign traffic, calibrate on early Wednesday benign traffic, and test on one Wednesday stream containing benign background traffic plus Slowloris, SlowHTTPTest, Hulk, and GoldenEye episodes.

            Every threshold, residual scale and CUSUM baseline is fitted on the calibration split only. Test labels are used only to compute metrics. The embedded snapshot is the same package and CLI tested locally.
            """
        ),
        code(
            """
            import base64, glob, io, json, lzma, os, platform, shutil, subprocess, sys, time
            from pathlib import Path

            print("Python:", sys.version.replace("\\n", " "))
            try:
                import torch
                print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
                if torch.cuda.is_available():
                    print("CUDA:", torch.version.cuda, "| GPU:", torch.cuda.get_device_name(0))
                    print("GPU count:", torch.cuda.device_count())
                else:
                    raise RuntimeError("This experiment is configured for a GPU Kaggle session, but CUDA is unavailable.")
            except ImportError as exc:
                raise RuntimeError("PyTorch is required for the GPU experiment") from exc

            matches = sorted(glob.glob("/kaggle/input/**/friday_benign.csv", recursive=True))
            if not matches:
                raise FileNotFoundError("Could not locate friday_benign.csv under /kaggle/input")
            DATA_ROOT = str(Path(matches[0]).parent)
            print("DATA_ROOT:", DATA_ROOT)
            required = [
                "friday_benign.csv", "ddos_loit.csv",
                "monday_benign.csv", "wednesday_benign.csv",
                "dos_slowloris.csv", "dos_slowhttptest.csv", "dos_hulk.csv", "dos_golden_eye.csv",
            ]
            for name in required:
                path = Path(DATA_ROOT) / name
                assert path.exists(), f"Missing dataset file: {path}"
                print(f"  {name:24s} {path.stat().st_size / 1e6:8.1f} MB")
            """
        ),
        code(
            f"""
            REPO_LZMA_B64 = "{b64}"
            REPO_DIR = Path("/kaggle/working/entropycast_repo")
            if REPO_DIR.exists():
                shutil.rmtree(REPO_DIR)
            REPO_DIR.mkdir(parents=True)
            payload = lzma.decompress(base64.b64decode(REPO_LZMA_B64))
            chunks = payload.split(b"\\n<<<ENTROPYCAST_FILE>>>\\n")
            for chunk in chunks:
                rel_b, content = chunk.split(b"\\n", 1)
                target = REPO_DIR / rel_b.decode("utf-8")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            names = sorted(str(p.relative_to(REPO_DIR)) for p in REPO_DIR.rglob("*") if p.is_file())
            print("Extracted", len(names), "files to", REPO_DIR)
            for name in names:
                print(" ", name)
            assert len(names) >= 12
            """
        ),
        code(
            """
            RESULTS_ROOT = Path("/kaggle/working/entropycast_results")
            RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

            def run_experiment_cli(config_name: str, output_name: str) -> Path:
                out_dir = RESULTS_ROOT / output_name
                if out_dir.exists():
                    shutil.rmtree(out_dir)
                env = os.environ.copy()
                env["PYTHONPATH"] = str(REPO_DIR / "src") + os.pathsep + env.get("PYTHONPATH", "")
                env["PYTHONUNBUFFERED"] = "1"
                env["OMP_NUM_THREADS"] = "4"
                cmd = [
                    sys.executable, "-m", "entropycast.cli", "run",
                    "--config", str(REPO_DIR / "configs" / config_name),
                    "--data-root", DATA_ROOT,
                    "--output", str(out_dir),
                ]
                print("Command:", " ".join(cmd), flush=True)
                started = time.time()
                subprocess.run(cmd, cwd=str(REPO_DIR), env=env, check=True)
                print(f"Finished {output_name} in {time.time() - started:.1f} s", flush=True)
                return out_dir

            def display_results(out_dir: Path, title: str) -> None:
                import pandas as pd
                from IPython.display import Image, Markdown, display
                display(Markdown(f"## {title}"))
                summary = json.loads((out_dir / "summary.json").read_text())
                print("Elapsed seconds:", round(summary["elapsed_seconds"], 1))
                print("Environment:", {k: summary["environment"].get(k) for k in ("selected_device", "torch", "torch_cuda", "cuda_device_name")})
                print("Split summary:", json.dumps(summary["split_summary"], indent=2))
                det_agg = pd.read_csv(out_dir / "detection_seed_aggregate.csv")
                wanted = ["model", "variant", "channel"]
                prefixes = (
                    "precision_mean", "recall_mean", "f1_mean", "fpr_mean",
                    "episode_recall_mean", "detected_attack_episodes_mean",
                    "false_alarms_per_hour_mean", "delay_seconds_mean_mean",
                    "score_pr_auc_mean", "score_roc_auc_mean",
                )
                cols = [c for c in det_agg.columns if c in wanted or c in prefixes]
                main = det_agg[det_agg["variant"] == "cusum_gated_adaptive"][cols].copy()
                display(Markdown("### Proposed gated-adaptive CUSUM (mean over seeds)"))
                display(main.round(3))
                fixed = det_agg[det_agg["variant"] == "cusum_fixed"][cols].copy()
                display(Markdown("### Fixed-baseline CUSUM (mean over seeds)"))
                display(fixed.round(3))
                fc_agg = pd.read_csv(out_dir / "forecast_seed_aggregate.csv")
                fc_macro = fc_agg[(fc_agg["scope"] == "all") & (fc_agg["channel"] == "macro")]
                display(Markdown("### Test forecast accuracy, macro over channels (mean over seeds)"))
                display(fc_macro[[c for c in ["model", "target_horizon", "mae_mean", "rmse_mean", "r2_mean", "nmae_mean"] if c in fc_macro.columns]].round(4))
                for plot_name in ("forecast_example.png", "detection_example.png"):
                    plot_path = out_dir / "plots" / plot_name
                    if plot_path.exists():
                        display(Image(filename=str(plot_path)))
            """
        ),
        code(
            """
            primary_dir = run_experiment_cli("bccc_ddos_loit.yaml", "primary_ddos_loit")
            """
        ),
        code(
            """
            display_results(primary_dir, "Primary experiment — Friday DDoS-LOIT")
            """
        ),
        code(
            """
            multi_dir = run_experiment_cli("bccc_multi_dos.yaml", "multi_dos")
            """
        ),
        code(
            """
            display_results(multi_dir, "Secondary experiment — Wednesday multi-DoS")
            """
        ),
        code(
            """
            import pandas as pd

            for out_dir in (primary_dir, multi_dir):
                det = pd.read_csv(out_dir / "detection_metrics.csv")
                main = det[det["variant"] == "cusum_gated_adaptive"]
                type_cols = [c for c in main.columns if c.startswith("window_recall_type_")]
                if type_cols:
                    print(out_dir.name, "per-attack-family window recall (mean over models/seeds):")
                    print(main[["model", "seed"] + type_cols].groupby("model")[type_cols].mean().round(3).to_string())

            # Bundle compact artifacts for download; arrays and plots are included.
            bundle_base = "/kaggle/working/entropycast_results_bundle"
            if Path(bundle_base + ".zip").exists():
                Path(bundle_base + ".zip").unlink()
            shutil.make_archive(bundle_base, "zip", root_dir="/kaggle/working", base_dir="entropycast_results")
            bundle = Path(bundle_base + ".zip")
            print("Bundle:", bundle, f"{bundle.stat().st_size / 1e6:.2f} MB")
            print("Output files:")
            for path in sorted(RESULTS_ROOT.rglob("*")):
                if path.is_file():
                    print(f"  {path.relative_to(RESULTS_ROOT)}  ({path.stat().st_size} bytes)")
            """
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "kaggle": {"accelerator": "gpu", "dataSources": ["bcccdatasets/network-intrusion-detection"]},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None)
    parser.add_argument("--b64-only", action="store_true")
    args = parser.parse_args()
    if args.b64_only:
        print(snapshot_b64())
        return
    nb = build_notebook()
    output = Path(args.output) if args.output else ROOT / "kaggle" / "entropycast_gpu_experiment.ipynb"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {output} ({output.stat().st_size} bytes, {len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
