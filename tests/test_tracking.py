"""Checks of train.py's alag run handling. No game and no GPU; logs go to a temporary
folder, and ALAG_NO_REGISTRY keeps that folder out of alag's list of log folders."""

import json

import pytest

import train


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
    return train._open_tracker(config, state, FakeAgent(), rounds)


def logged_steps(tracker, key):
    with open(f"{tracker.path}/metrics.csv") as f:
        return [line.split(",")[0] for line in f if f",{key}," in line]


def test_a_resumed_training_state_continues_its_run(tmp_path):
    first = open_tracker(tmp_path, {})
    first.log({"game/win_rate": 0.5}, step=1)
    first.close()
    assert first.experiment == f"arch{train.ARCH_VERSION}"

    resumed = open_tracker(tmp_path, {"alag_experiment": first.experiment})
    resumed.log({"game/win_rate": 0.6}, step=2)
    resumed.close()
    assert resumed.path == first.path
    assert logged_steps(resumed, "game/win_rate") == ["1", "2"]

    fresh = open_tracker(tmp_path, {})   # no training state: a new run beside the first
    fresh.close()
    assert fresh.experiment == f"arch{train.ARCH_VERSION}-2"


def test_the_run_config_records_the_agent_and_current_settings(tmp_path):
    first = open_tracker(tmp_path, {}, rounds=50)
    first.close()
    resumed = open_tracker(tmp_path, {"alag_experiment": first.experiment}, rounds=80)
    resumed.close()
    with open(f"{resumed.path}/config.json") as f:
        config = json.load(f)
    assert config["arch_version"] == train.ARCH_VERSION
    assert config["agent"] == {"lr": 3e-4, "gamma": 0.999}
    assert config["training"] == {"rounds": 80}   # the settings of the latest resume


def test_an_unknown_logging_setting_is_refused(tmp_path):
    with pytest.raises(ValueError, match="stall_after"):
        open_tracker(tmp_path, {}, stall_after=5)


class FakeTracker:
    def __init__(self):
        self.events = []
        self.texts = []
        self.tags = []

    def event(self, name, step=None, **details):
        self.events.append((name, step, details))

    def text(self, message, step=None):
        self.texts.append((step, message))

    def tag(self, *tags):
        self.tags.extend(tags)


def make_trainer(milestones=()):
    """A Trainer with only what its event reporting reads: the real arch4 curriculum
    (train_arch4.toml, whose first stage is Passive) and a FakeTracker."""
    trainer = train.Trainer.__new__(train.Trainer)
    import tomllib

    from hannibal.scaffold import ACTION_IDS

    with (train.TRAIN_CONFIG_PATH.parent / "train_arch4.toml").open("rb") as f:
        config = tomllib.load(f)
    trainer.curriculum = train.Curriculum.from_config(
        config, scripted_bots=train.SCRIPTED_BOTS, action_names=ACTION_IDS
    )
    trainer.tracker = FakeTracker()
    trainer.milestones = set(milestones)
    return trainer


def first_blood_game(trainer):
    """A game against first_blood's only opponent, Passive."""
    matchup = trainer.curriculum.sample(train.random.Random(0))
    assert matchup.name == "Passive"
    return train.Game(matchup=matchup, map_name="Simple64", stage_index=0, hannibal_elo=1200,
                      opponent_elo=1200)


def test_firsts_are_marked_once_and_survive_a_resume():
    trainer = make_trainer()
    first = first_blood_game(trainer)
    trainer._mark_firsts(first, 0.0, round_num=1)
    trainer._mark_firsts(first, 1.0, round_num=2)
    trainer._mark_firsts(first, 1.0, round_num=3)
    assert [(name, step) for name, step, _ in trainer.tracker.events] == [
        ("first game vs", 1), ("first win vs", 2),
    ]
    assert trainer.tracker.events[1][2] == {"opponent": "Passive", "map": "Simple64", "stage": "first_blood"}

    resumed = make_trainer(trainer.milestones)   # the training state keeps the milestones
    resumed._mark_firsts(first, 1.0, round_num=4)
    assert resumed.tracker.events == []


def test_a_promotion_reports_how_and_what_changes():
    trainer = make_trainer()
    curriculum = trainer.curriculum
    passed = curriculum.stage
    rng = train.random.Random(0)
    while curriculum.stage is passed:
        curriculum.record(curriculum.sample(rng), 1.0)
    trainer._report_promotion(passed, round_num=12)
    name, step, details = trainer.tracker.events[0]
    assert (name, step) == ("promoted", 12)
    assert details["passed"] == passed.name and details["stage"] == curriculum.stage.name
    assert details["games_taken"] >= passed.promote_min_games
    assert details["gate_win_rate"] == 1.0
    assert details["unlocked_actions"] == sorted(set(passed.locked_actions) - set(curriculum.stage.locked_actions))
    assert details["gamma"] == curriculum.stage.gamma
    assert trainer.tracker.tags == [curriculum.stage.name]


def test_every_opponent_of_the_curriculum_gets_a_chart(tmp_path):
    curriculum = make_trainer().curriculum
    labels = train._opponent_labels(curriculum)
    assert labels[:3] == ["Passive", "VeryEasy", "Easy"]       # in stage order
    assert "self-play" in labels and "CannonRushBot" in labels  # scripted "any" lists every bot
    assert len(labels) == len(set(labels))
    tracker = train._open_tracker(
        {"training": {"rounds": 5}, "logging": {"root": str(tmp_path), "system_metrics": False}},
        {}, FakeAgent(), 5, labels,
    )
    tracker.close()
    with open(f"{tmp_path}/{tracker.group}/layout.json") as f:
        layout = json.load(f)
    text = json.dumps(layout)
    assert "vs/Passive" in text and "vs_win_rate/self-play" in text
    assert train.WIN_RATE_BY_OPPONENT in text and train.RESULTS_BY_OPPONENT in text
