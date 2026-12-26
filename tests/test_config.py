from __future__ import annotations

import copy
from pathlib import Path

import pytest

from entropycast.config import ConfigError, config_from_dict, load_config, parse_seeds
from conftest import synthetic_config_dict


def test_primary_repository_config_loads():
    path = Path(__file__).resolve().parents[1] / "configs" / "bccc_ddos_loit.yaml"
    cfg = load_config(path)
    assert cfg.dataset.name == "bccc-cic-ids2017-friday-ddos-loit"
    assert cfg.dataset.test[0].sources[0].path == "friday_benign.csv"
    assert cfg.model.horizon == 3 and cfg.model.seq_len == 10
    assert cfg.detector.target_false_alarms_per_hour == 0.5
    assert len(cfg.model.seeds) == 3


def test_config_rejects_duplicate_or_unknown_channels():
    raw = synthetic_config_dict()
    raw["dataset"]["channels"] = ["src_ip", "src_ip"]
    with pytest.raises(ConfigError, match="duplicates"):
        config_from_dict(raw)
    raw = synthetic_config_dict()
    raw["dataset"]["channels"] = ["src_ip", "not_a_channel"]
    with pytest.raises(ConfigError, match="Unknown entropy channels"):
        config_from_dict(raw)


def test_config_rejects_missing_split_and_unknown_keys():
    raw = synthetic_config_dict()
    del raw["dataset"]["test"]
    with pytest.raises(ConfigError, match="dataset.test"):
        config_from_dict(raw)
    raw = synthetic_config_dict()
    raw["model"]["mystery"] = 1
    with pytest.raises(ConfigError, match="Unknown keys in model"):
        config_from_dict(raw)
    raw = synthetic_config_dict()
    raw["detector"]["target_false_alarms_per_hour"] = 0
    with pytest.raises(ConfigError, match="target_false_alarms_per_hour"):
        config_from_dict(raw)


def test_seed_parsing():
    assert parse_seeds("42, 43,44") == [42, 43, 44]
    assert parse_seeds([1, 2]) == [1, 2]
    with pytest.raises(ConfigError):
        parse_seeds("")
