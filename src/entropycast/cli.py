"""Command-line interface for EntropyCast."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError, load_config, parse_seeds


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="entropycast",
        description="Calibrated multivariate entropy forecasting and sequential DDoS detection.",
    )
    parser.add_argument("--version", action="version", version=f"entropycast {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run a configured experiment and write artifacts.")
    run.add_argument("--config", required=True, help="Path to an experiment YAML file.")
    run.add_argument(
        "--data-root", action="append", default=[],
        help="Directory to search for configured CSV files (repeatable).",
    )
    run.add_argument("--output", required=True, help="Output directory for metrics, arrays, and plots.")
    run.add_argument("--models", default=None, help="Comma-separated override of model names.")
    run.add_argument("--seeds", default=None, help="Comma-separated override of random seeds.")
    run.add_argument("--epochs", type=int, default=None, help="Override model.epochs (for smoke tests).")
    run.add_argument("--no-univariate", action="store_true", help="Skip single-channel ablation variants.")
    run.add_argument("--no-plots", action="store_true", help="Skip figure generation.")
    run.add_argument("--quiet", action="store_true", help="Suppress progress logging.")

    inspect = sub.add_parser("inspect-data", help="Build splits and print their dimensions/timestamps.")
    inspect.add_argument("--config", required=True)
    inspect.add_argument("--data-root", action="append", default=[])
    inspect.add_argument("--output", default=None, help="Optional JSON file for the split summary.")

    validate = sub.add_parser("validate-config", help="Validate a YAML experiment configuration.")
    validate.add_argument("--config", required=True)

    idqs = sub.add_parser(
        "idqs-run",
        help="Run the benign-calibrated IDQS re-implementation comparator and write artifacts.",
    )
    idqs.add_argument("--config", required=True)
    idqs.add_argument("--data-root", action="append", default=[])
    idqs.add_argument("--output", required=True)
    idqs.add_argument("--seeds", default=None, help="Comma-separated override of random seeds.")
    idqs.add_argument("--epochs", type=int, default=None, help="Override RTP-QoS training epochs.")
    idqs.add_argument("--cache-dir", default=None, help="Optional directory for cached IDQS slot tables.")
    idqs.add_argument("--cache-name", default=None, help="Prefix for cached IDQS slot tables.")
    idqs.add_argument("--quiet", action="store_true", help="Suppress progress logging.")
    return parser


def _resolve_roots(cli_roots: list[str], config_root: str | None) -> list[str]:
    roots: list[str] = []
    if config_root:
        roots.append(config_root)
    for root in cli_roots:
        if root not in roots:
            roots.append(root)
    if not roots:
        roots = ["."]
    return roots


def _run(args: argparse.Namespace) -> int:
    from .evaluation import run_experiment

    config = load_config(args.config)
    if args.epochs is not None:
        if args.epochs < 1:
            raise ConfigError("--epochs must be >= 1")
        config.model.epochs = int(args.epochs)
    models = None
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = parse_seeds(args.seeds) if args.seeds else None
    roots = _resolve_roots(args.data_root, config.data_root)
    summary = run_experiment(
        config,
        data_roots=roots,
        output_dir=args.output,
        models=models,
        seeds=seeds,
        include_univariate=not args.no_univariate,
        make_plots=not args.no_plots,
        verbose=not args.quiet,
    )
    print(json.dumps({
        "output": str(Path(args.output).resolve()),
        "elapsed_seconds": summary["elapsed_seconds"],
        "main_variant": summary["main_variant"],
        "models": summary["models"],
        "seeds": summary["seeds"],
        "test_split": summary["split_summary"]["test"],
    }, indent=2))
    return 0


def _inspect(args: argparse.Namespace) -> int:
    from .evaluation import build_experiment_data, window_seconds
    from .metrics import binary_episodes
    import pandas as pd

    config = load_config(args.config)
    roots = _resolve_roots(args.data_root, config.data_root)
    data = build_experiment_data(config, roots, verbose=False)
    out: dict[str, object] = {"window_seconds": window_seconds(config.dataset.window), "splits": {}}
    for name, split in data.splits.items():
        ts = pd.to_datetime(split.raw.timestamps)
        labels = split.raw.labels[:, 0]
        out["splits"][name] = {
            "n_sequences": len(split.raw),
            "first_target_timestamp": ts[0].isoformat() if len(ts) else None,
            "last_target_timestamp": ts[-1].isoformat() if len(ts) else None,
            "attack_windows_h0": int(labels.sum()),
            "attack_episodes": [
                {"start": ts[s].isoformat(), "end": ts[e].isoformat(), "windows": e - s + 1}
                for s, e in binary_episodes(labels, max_gap=config.detector.episode_gap_windows)
            ],
            "channels": config.dataset.channels,
            "raw_target_mean_by_channel": split.raw.Y.mean(axis=(0, 1)).tolist(),
        }
    text = json.dumps(out, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    return 0


def _run_idqs(args: argparse.Namespace) -> int:
    from .idqs import run_idqs_comparison

    config = load_config(args.config)
    seeds = parse_seeds(args.seeds) if args.seeds else None
    roots = _resolve_roots(args.data_root, config.data_root)
    summary = run_idqs_comparison(
        config,
        data_roots=roots,
        output_dir=args.output,
        seeds=seeds,
        cache_dir=args.cache_dir,
        cache_name=args.cache_name,
        epochs=args.epochs,
        verbose=not args.quiet,
    )
    print(json.dumps({
        "output": str(Path(args.output).resolve()),
        "method": summary["method"],
        "seeds": summary["seeds"],
        "detection_aggregate": summary["detection_aggregate"],
        "runtime": summary["runtime"],
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _run(args)
        if args.command == "inspect-data":
            return _inspect(args)
        if args.command == "validate-config":
            config = load_config(args.config)
            print(f"OK: {args.config} (dataset={config.dataset.name})")
            return 0
        if args.command == "idqs-run":
            return _run_idqs(args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"Unknown command {args.command}")
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
