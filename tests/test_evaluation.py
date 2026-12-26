from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from entropycast.evaluation import run_experiment
from conftest import synthetic_config_dict
from entropycast.config import config_from_dict


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("e2e")
    from conftest import write_synthetic_flows

    flow_path = write_synthetic_flows(base / "synthetic.csv")
    config = config_from_dict(synthetic_config_dict(flow_path.name))
    output_dir = base / "out"
    summary = run_experiment(
        config, data_roots=[base], output_dir=output_dir,
        include_univariate=True, make_plots=True, verbose=False,
    )
    return {"base": base, "flow_path": flow_path, "config": config, "output_dir": output_dir, "summary": summary}


def test_run_experiment_writes_all_artifacts(synthetic_run):
    out: Path = synthetic_run["output_dir"]
    for name in [
        "summary.json", "config_snapshot.yaml", "environment.json",
        "detection_metrics.csv", "forecast_metrics.csv", "detection_seed_aggregate.csv",
        "forecast_seed_aggregate.csv", "attribution_alarms.csv", "runs.csv",
        "plots/forecast_example.png", "plots/detection_example.png",
    ]:
        path = out / name
        assert path.exists() and path.stat().st_size > 0, name

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["main_variant"] == "cusum_gated_adaptive"
    assert summary["models"] == ["persistence", "ridge", "hybrid"]
    assert summary["seeds"] == [7]
    assert summary["split_summary"]["test"]["n_sequences"] == 38
    assert summary["split_summary"]["test"]["attack_episodes"] == 1
    assert summary["environment"]["selected_device"] in {"cpu", "cuda", "mps"}

    det = pd.read_csv(out / "detection_metrics.csv")
    expected = {"conformal_threshold", "cusum_fixed", "cusum_gated_adaptive"}
    expected |= {f"cusum_univariate_{c}" for c in synthetic_run["config"].dataset.channels}
    assert expected.issubset(set(det["variant"]))
    assert set(det["model"]) == {"persistence", "ridge", "hybrid"}
    # The synthetic attack is a large entropy collapse, so all proposed variants should find the episode.
    main = det[det["variant"] == "cusum_gated_adaptive"]
    assert len(main) == 3
    assert (main["attack_episodes"] == 1).all()
    assert (main["episode_recall"] == 1.0).all()
    assert (main["detected_attack_episodes"] == 1).all()
    assert (main["true_alarm_triggers"] > 0).all()
    assert (main["precision"] > 0.3).all()
    assert (main["f1"] > 0.4).all()

    fc = pd.read_csv(out / "forecast_metrics.csv")
    assert set(fc["target_horizon"]) == {0, 1}
    assert set(fc["scope"]) == {"all", "benign", "attack"}
    assert set(fc["channel"]) == set(synthetic_run["config"].dataset.channels) | {"macro"}
    agg = pd.read_csv(out / "forecast_seed_aggregate.csv")
    assert "mae_mean" in agg.columns and "mae_std" in agg.columns
    det_agg = pd.read_csv(out / "detection_seed_aggregate.csv")
    assert "f1_mean" in det_agg.columns

    arrays = np.load(out / "arrays" / "persistence_seed7.npz", allow_pickle=False)
    assert arrays["labels"].shape == (38,)
    assert arrays["scores"].shape == (38,)
    assert arrays["channel_scores"].shape == (38, 5)
    assert arrays["q"].shape == (2, 5)
    assert arrays["alarm_fixed"].shape == (38,)
    assert arrays["alarm_adaptive"].shape == (38,)
    assert list(arrays["channel_names"]) == synthetic_run["config"].dataset.channels

    att = pd.read_csv(out / "attribution_alarms.csv")
    assert not att.empty
    assert {"side", "top_channel", "top_weight"}.issubset(att.columns)


def test_test_labels_do_not_influence_fitted_scores_or_alarms(synthetic_run, tmp_path):
    """Relabel test flows as benign without changing any flow feature or timestamp."""
    base: Path = synthetic_run["base"]
    original = pd.read_csv(synthetic_run["flow_path"])
    relabeled = original.copy()
    test_start = pd.Timestamp("2017-07-07 08:06:30")
    relabeled.loc[pd.to_datetime(relabeled["timestamp"]) >= test_start, "label"] = "Benign"
    relabeled_path = tmp_path / "synthetic_relabeled_test.csv"
    relabeled.to_csv(relabeled_path, index=False)

    config2 = copy.deepcopy(synthetic_run["config"])
    for split_name in ("train", "validation", "calibration", "test"):
        for segment in getattr(config2.dataset, split_name):
            for source in segment.sources:
                source.path = relabeled_path.name
    config2.detector.bootstrap_samples = 0
    out2 = tmp_path / "out_relabeled"
    summary2 = run_experiment(
        config2, data_roots=[tmp_path], output_dir=out2,
        models=["persistence"], seeds=[7], include_univariate=False, make_plots=False, verbose=False,
    )
    assert summary2["split_summary"]["test"]["attack_target_windows"] == 0
    # Same persistence, same seeds, same features => identical scores and alarms.
    # Test labels only changed evaluation, never calibration or detection.
    # (Plotting and bootstrap are omitted; neither affects alarms.)
    npz2 = np.load(out2 / "arrays" / "persistence_seed7.npz", allow_pickle=False)
    npz1 = np.load(base / "out" / "arrays" / "persistence_seed7.npz", allow_pickle=False)
    np.testing.assert_allclose(npz2["scores"], npz1["scores"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(npz2["alarm_fixed"], npz1["alarm_fixed"])
    np.testing.assert_array_equal(npz2["alarm_adaptive"], npz1["alarm_adaptive"])
    np.testing.assert_allclose(npz2["q"], npz1["q"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(npz2["y_pred_h0"], npz1["y_pred_h0"], rtol=0, atol=1e-12)
    assert npz2["labels"].sum() == 0
    det2 = pd.read_csv(out2 / "detection_metrics.csv")
    assert (det2["attack_windows"] == 0).all()
    assert (det2["false_alarm_episodes"] > 0).any()  # same alarms are now false alarms
