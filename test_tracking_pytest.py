"""Checks of self_play.py's alag run handling. No game and no GPU; logs go to a temporary
folder, and ALAG_NO_REGISTRY keeps that folder out of alag's list of log folders."""

import json

import pytest

import self_play


class FakeAgent:
    def hyperparameters(self):
        return {"lr": 3e-4, "gamma": 0.999}


@pytest.fixture(autouse=True)
def no_registry(monkeypatch):
    monkeypatch.setenv("ALAG_NO_REGISTRY", "1")


def open_tracker(tmp_path, state, rounds=50, **logging):
    config = {
        "training": {"rounds": rounds},
        "logging": {"root": str(tmp_path), "system_metrics": False, **logging},
    }
    return self_play._open_tracker(config, state, FakeAgent(), rounds)


def logged_steps(tracker, key):
    with open(f"{tracker.path}/metrics.csv") as f:
        return [line.split(",")[0] for line in f if f",{key}," in line]


def test_a_resumed_training_state_continues_its_run(tmp_path):
    first = open_tracker(tmp_path, {})
    first.log({"game/win_rate": 0.5}, step=1)
    first.close()
    assert first.experiment == f"arch{self_play.ARCH_VERSION}"

    resumed = open_tracker(tmp_path, {"alag_experiment": first.experiment})
    resumed.log({"game/win_rate": 0.6}, step=2)
    resumed.close()
    assert resumed.path == first.path
    assert logged_steps(resumed, "game/win_rate") == ["1", "2"]

    fresh = open_tracker(tmp_path, {})   # no training state: a new run beside the first
    fresh.close()
    assert fresh.experiment == f"arch{self_play.ARCH_VERSION}-2"


def test_the_run_config_records_the_agent_and_current_settings(tmp_path):
    first = open_tracker(tmp_path, {}, rounds=50)
    first.close()
    resumed = open_tracker(tmp_path, {"alag_experiment": first.experiment}, rounds=80)
    resumed.close()
    with open(f"{resumed.path}/config.json") as f:
        config = json.load(f)
    assert config["arch_version"] == self_play.ARCH_VERSION
    assert config["agent"] == {"lr": 3e-4, "gamma": 0.999}
    assert config["training"] == {"rounds": 80}   # the settings of the latest resume


def test_an_unknown_logging_setting_is_refused(tmp_path):
    with pytest.raises(ValueError, match="stall_after"):
        open_tracker(tmp_path, {}, stall_after=5)
