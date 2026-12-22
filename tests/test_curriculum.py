"""Curriculum logic: train.toml parsing, opponent sampling, promotion, PFSP and resume.

Needs neither the game nor a GPU.
"""

import json
import random
from collections import Counter
from pathlib import Path

import pytest

from hannibal.curriculum import Curriculum, Matchup

TRAIN_TOML = Path(__file__).resolve().parents[1] / "train.toml"            # arch5
ARCH4_TOML = Path(__file__).resolve().parents[1] / "train_arch4.toml"
# Class names of opponents.SCRIPTED_BOTS (not imported: that loads sc2 and every bot).
SCRIPTED_BOTS = [
    "Hydralisk", "BroodlordBot", "ZergRushBot", "CannonRushBot", "ThreebaseVoidrayBot",
    "WarpGateBot", "CyclonePush", "MassReaperBot", "BCRushBot", "ProxyRaxBot",
]


def stage(name="s1", **overrides):
    raw = {
        "name": name,
        "maps": ["Simple64"],
        "time_limit_minutes": 10,
        "shaping_scale": 1.0,
        "ent_coef": 0.05,
        "promote": {"win_rate": 0.75, "window": 4},
        "opponents": [{"kind": "passive"}],
    }
    raw.update(overrides)
    return raw


FINAL = {
    "name": "final",
    "maps": ["ladder"],
    "time_limit_minutes": 30,
    "shaping_scale": 0.1,
    "ent_coef": 0.01,
    "opponents": [{"kind": "builtin", "difficulty": "Hard"}, {"kind": "self", "pick": "pfsp"}],
}


def make(*stages, pfsp=None, **kwargs):
    config = {"stages": list(stages) or [stage(), FINAL]}
    if pfsp is not None:
        config["pfsp"] = pfsp
    kwargs.setdefault("scripted_bots", SCRIPTED_BOTS)
    return Curriculum.from_config(config, **kwargs)


def play(curriculum, results, rng=None):
    """Record results for opponents sampled from the current stage; returns promotions."""
    rng = rng or random.Random(0)
    promotions = []
    for result in results:
        promotions.append(curriculum.record(curriculum.sample(rng), result))
    return promotions


# ── train.toml ───────────────────────────────────────────────────────────────

def test_train_toml_is_a_valid_arch5_curriculum():
    from hannibal.rl5 import ACTION_NAMES
    from hannibal.teachers import TEACHERS

    curriculum = Curriculum.from_toml(TRAIN_TOML, scripted_bots=SCRIPTED_BOTS, action_names=ACTION_NAMES,
                                      teachers=TEACHERS)
    stages = curriculum.stages
    assert all(s.promote_win_rate is not None for s in stages[:-1])
    assert stages[-1].promote_win_rate is None
    shaping = [s.shaping_scale for s in stages]
    assert shaping == sorted(shaping, reverse=True), "shaping only fades"
    gammas = [s.gamma for s in stages]
    assert gammas == sorted(gammas), "the horizon only grows"
    assert any(o.kind == "teacher" for o in stages[-1].opponents)
    assert not any(o.kind == "self" for o in stages[0].opponents)


def test_arch4_train_toml_is_a_valid_curriculum():
    from hannibal.scaffold import ACTION_IDS

    curriculum = Curriculum.from_toml(ARCH4_TOML, scripted_bots=SCRIPTED_BOTS, action_names=ACTION_IDS)
    stages = curriculum.stages
    assert len(stages) >= 3
    assert [o.kind for o in stages[0].opponents] == ["passive"], "learning starts against an idle bot"
    assert all(s.promote_win_rate is not None for s in stages[:-1])
    assert stages[-1].promote_win_rate is None
    shaping = [s.shaping_scale for s in stages]
    assert shaping == sorted(shaping, reverse=True), "shaping only fades"
    assert shaping[-1] < shaping[0]
    ent = [s.ent_coef for s in stages]
    assert ent == sorted(ent, reverse=True)
    gammas = [s.gamma for s in stages]
    assert all(g is not None for g in gammas)
    assert gammas == sorted(gammas), "the horizon only grows, as games get longer"
    assert gammas[-1] > gammas[0]
    # Self-play only once the agent can beat scripted opponents, never at the start.
    assert not any(o.kind == "self" for s in stages[:2] for o in s.opponents)
    assert any(o.kind == "self" for o in stages[-1].opponents)


# ── Validation ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    ("bad_stage", "message"),
    [
        (stage(shaping_sacle=1.0), "unknown keys"),
        (stage(gamma=1.0), "gamma"),
        (stage(gamma=0.0), "gamma"),
        (stage(opponents=[{"kind": "builtin", "difficulty": "Impossible"}]), "difficulty"),
        (stage(opponents=[{"kind": "scripted", "bot": "NoSuchBot"}]), "unknown scripted bot"),
        (stage(opponents=[{"kind": "robot"}]), "kind"),
        (stage(opponents=[{"kind": "passive", "weight": 0}]), "weight"),
        (stage(opponents=[{"kind": "passive", "race": "elf"}]), "race"),
        (stage(opponents=[]), "no opponents"),
        (stage(maps=[]), "no maps"),
        (stage(promote={"window": 4}), "win_rate"),
        (stage(opponents=[{"kind": "self"}]), "gate opponent"),
    ],
)
def test_invalid_config_is_rejected(bad_stage, message):
    with pytest.raises(ValueError, match=message):
        make(bad_stage, FINAL)


def test_unknown_locked_action_is_rejected():
    with pytest.raises(ValueError, match="locked_actions"):
        make(stage(locked_actions=["build_death_star"]), FINAL, action_names={"morph_to_lair"})


def test_duplicate_stage_names_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        make(stage("same"), stage("same"))


# ── Promotion ────────────────────────────────────────────────────────────────

def test_promotion_needs_a_full_window_at_the_win_rate():
    curriculum = make()
    assert play(curriculum, [1, 1, 1]) == [False, False, False]   # window of 4 not full yet
    assert curriculum.record(curriculum.sample(random.Random(0)), 1) is True
    assert curriculum.stage.name == "final"
    assert curriculum.games_in_stage == 0
    assert curriculum.gate_win_rate() is None
    assert curriculum.last_promotion == {"games": 4, "gate_win_rate": 1.0}   # for the "promoted" event


def test_window_slides_over_old_losses():
    curriculum = make()
    # Game 4: 0,0,1,1 = 50%. Game 5: the window drops the first loss, 0,1,1,1 = 75%.
    assert play(curriculum, [0, 0, 1, 1, 1]) == [False, False, False, False, True]


def test_ties_do_not_count_as_wins():
    curriculum = make()
    assert not any(play(curriculum, [0.5] * 10))
    assert curriculum.stage.name == "s1"
    assert curriculum.gate_win_rate() == 0.0


def test_min_games_holds_promotion_back():
    curriculum = make(stage(promote={"win_rate": 0.75, "window": 4, "min_games": 6}), FINAL)
    assert play(curriculum, [1] * 6) == [False] * 5 + [True]


def test_review_games_do_not_gate_promotion():
    curriculum = make(
        stage(opponents=[
            {"kind": "builtin", "difficulty": "Easy", "weight": 1e-9},
            {"kind": "builtin", "difficulty": "VeryEasy", "weight": 1.0, "gate": False},
        ]),
        FINAL,
    )
    assert not any(play(curriculum, [1] * 20))   # every game is the review opponent
    assert curriculum.gate_games() == 0
    assert curriculum.games_in_stage == 20


def test_self_play_never_gates():
    curriculum = make(stage(opponents=[{"kind": "self", "gate": True}, {"kind": "passive"}]), FINAL)
    assert [o.gate for o in curriculum.stage.opponents] == [False, True]


def test_last_stage_never_promotes():
    curriculum = make(stage(), FINAL)
    play(curriculum, [1] * 4)
    curriculum.add_snapshot("hannibal_v1.pt")
    assert not any(play(curriculum, [1] * 50))
    assert curriculum.stage.name == "final"


# ── Opponents ────────────────────────────────────────────────────────────────

def test_sampling_follows_weights():
    curriculum = make(stage(opponents=[
        {"kind": "builtin", "difficulty": "Easy", "weight": 3},
        {"kind": "builtin", "difficulty": "Medium", "weight": 1},
    ]), FINAL)
    rng = random.Random(1)
    counts = Counter(curriculum.sample(rng).name for _ in range(4000))
    assert counts["Easy"] / 4000 == pytest.approx(0.75, abs=0.03)


def test_passive_race_is_resolved_and_builtin_names_are_stable():
    curriculum = make(stage(opponents=[{"kind": "passive"}]), FINAL)
    rng = random.Random(2)
    races = {curriculum.sample(rng).race for _ in range(100)}
    assert races == {"terran", "zerg", "protoss"}
    hard = make(stage(opponents=[{"kind": "builtin", "difficulty": "Hard", "race": "zerg"}]), FINAL)
    assert hard.sample(rng).name == "Hard_zerg"


def test_scripted_any_picks_from_all_bots():
    curriculum = make(stage(opponents=[{"kind": "scripted", "bot": "any"}]), FINAL)
    rng = random.Random(3)
    picked = {curriculum.sample(rng).bot for _ in range(400)}
    assert picked == set(SCRIPTED_BOTS)


def test_self_play_waits_for_a_snapshot():
    curriculum = make(stage(opponents=[{"kind": "self"}, {"kind": "passive"}]), FINAL)
    rng = random.Random(4)
    assert {curriculum.sample(rng).spec.kind for _ in range(50)} == {"passive"}
    curriculum.add_snapshot("hannibal_v1.pt")
    assert "self" in {curriculum.sample(rng).spec.kind for _ in range(50)}


def test_only_self_play_without_snapshots_is_an_error():
    curriculum = make(stage(), {**FINAL, "opponents": [{"kind": "self"}]})
    play(curriculum, [1] * 4)
    with pytest.raises(RuntimeError, match="no snapshots"):
        curriculum.sample(random.Random(0))


# ── PFSP ─────────────────────────────────────────────────────────────────────

def _final_stage_with_snapshots(names, **pfsp):
    curriculum = make(stage(), {**FINAL, "opponents": [{"kind": "self"}]}, pfsp=pfsp or None)
    play(curriculum, [1] * 4)
    for name in names:
        curriculum.add_snapshot(name)
    return curriculum


def test_pfsp_favours_snapshots_we_lose_to():
    curriculum = _final_stage_with_snapshots(["easy.pt", "hard.pt"])
    spec = curriculum.stage.opponents[0]
    for _ in range(10):
        curriculum.record(Matchup(spec, "easy.pt", "zerg", checkpoint="easy.pt"), 1)
        curriculum.record(Matchup(spec, "hard.pt", "zerg", checkpoint="hard.pt"), 0)
    rng = random.Random(5)
    counts = Counter(curriculum.sample(rng).checkpoint for _ in range(2000))
    assert counts["hard.pt"] > 10 * counts["easy.pt"]


def test_pfsp_latest_and_pool_size():
    curriculum = _final_stage_with_snapshots([f"v{i}.pt" for i in range(10)], pool_size=3)
    rng = random.Random(6)
    assert curriculum.pick_snapshot("latest", rng) == "v9.pt"
    assert {curriculum.pick_snapshot("pfsp", rng) for _ in range(200)} == {"v7.pt", "v8.pt", "v9.pt"}


def test_pfsp_win_rate_follows_recent_games():
    curriculum = _final_stage_with_snapshots(["rival.pt"], memory=10)
    spec = curriculum.stage.opponents[0]
    matchup = curriculum.sample(random.Random(7))
    assert matchup.checkpoint == "rival.pt" and matchup.spec == spec
    for _ in range(100):
        curriculum.record(matchup, 0)
    # With memory 10, about 10 games count, plus the prior win and loss: p = 1/12.
    assert curriculum.win_probability("rival.pt") < 0.1
    for _ in range(40):
        curriculum.record(matchup, 1)
    assert curriculum.win_probability("rival.pt") > 0.85


# ── Saving ───────────────────────────────────────────────────────────────────

def test_state_survives_a_json_round_trip():
    curriculum = make(stage(), stage("s2"), FINAL)
    play(curriculum, [1, 1, 1, 1])          # promoted to s2
    play(curriculum, [1, 0])
    curriculum.add_snapshot("hannibal_v1.pt")
    state = json.loads(json.dumps(curriculum.state_dict()))

    restored = make(stage(), stage("s2"), FINAL)
    restored.load_state_dict(state)
    assert restored.stage.name == "s2"
    assert restored.games_in_stage == 2
    assert restored.gate_win_rate() == curriculum.gate_win_rate() == 0.5
    assert restored.snapshots == ["hannibal_v1.pt"]
    assert restored.records == curriculum.records


def test_state_finds_the_stage_by_name_after_edits():
    curriculum = make(stage(), stage("s2"), FINAL)
    play(curriculum, [1, 1, 1, 1])
    state = curriculum.state_dict()

    edited = make(stage("warmup"), stage(), stage("s2"), FINAL)   # a stage inserted in front
    edited.load_state_dict(state)
    assert edited.stage.name == "s2"


def test_only_so_many_games_against_bots_at_a_time():
    import tomllib
    from types import SimpleNamespace

    import train

    config = tomllib.loads(TRAIN_TOML.read_text())
    curriculum = Curriculum.from_config(config, scripted_bots=SCRIPTED_BOTS, teachers=train.TEACHERS,
                                        action_names=train.ACTION_NAMES)
    curriculum.add_snapshot("hannibal_v1.pt") if hasattr(curriculum, "add_snapshot") else None
    trainer = train.Trainer.__new__(train.Trainer)
    trainer.curriculum, trainer.rng, trainer.handovers = curriculum, random.Random(0), None
    trainer.playing, trainer.max_bot_games = {}, 1
    trainer.round_num, trainer.elo_ratings, trainer.hannibal_name = 0, {}, "hannibal"
    trainer.stage_maps = {s.name: ["Simple64"] for s in curriculum.stages}
    agent = SimpleNamespace(set_round_number=lambda n: None, apply_curriculum=lambda **k: None)
    slots = [SimpleNamespace(index=i, agent=agent) for i in range(7)]
    pick = random.Random(1)
    for name in ("hard", "league"):
        curriculum.stage_index = [s.name for s in curriculum.stages].index(name)
        trainer.playing.clear()
        most, bots = 0, 0
        for _ in range(2000):
            game = trainer.start_game(pick.choice(slots))
            bots += game.matchup.spec.kind != "builtin"
            most = max(most, sum(m.spec.kind != "builtin" for m in trainer.playing.values()))
        assert most == 1 and bots > 100
