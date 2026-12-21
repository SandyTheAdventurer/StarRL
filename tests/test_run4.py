"""Regression tests for opening coverage, DAgger and the fresh PPO line."""
import random
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import pretrain
import train
from hannibal.command_net import FALLBACK_SHARPNESS, _selection_log_prob
from hannibal.imitation import GamePool, ImitationConfig, sample_batch


class Game:
    style = 3

    def __len__(self):
        return 4000

    def slice(self, start, length):
        return {"frames": np.arange(start, start + length)}


def test_opening_batch_starts_at_zero_without_burn_or_style_leakage():
    cfg = ImitationConfig()
    pool = GamePool.__new__(GamePool)
    pool.games = [Game()]
    pool.rng = random.Random(7)
    batch, styles = sample_batch(pool, cfg, initial=True, dropout=1)
    assert batch["frames"].shape == (cfg.batch_size, cfg.seq_len)
    assert not batch["frames"][:, 0].any()
    assert not styles.any()
    batch, styles = sample_batch(pool, cfg, opening=True)
    assert batch["frames"].shape[1] == cfg.seq_len + cfg.burn_in
    assert max(batch["frames"][:, 0]) <= 1008
    assert np.all(styles == 3)


def test_specialist_pool_keeps_original_style_index(monkeypatch, tmp_path):
    from hannibal import imitation

    paths = [tmp_path / "first.npz", tmp_path / "second.npz"]
    monkeypatch.setattr(imitation, "_meta", lambda path: {
        "api_version": imitation.ACTION_API_VERSION,
        "teacher": "first" if path == paths[0] else "second",
    })
    monkeypatch.setattr(imitation, "GameData",
                        lambda path, style, *settings: SimpleNamespace(path=path, style=style))
    pool = GamePool(paths, ["first", "second"], 2, 0.999, random.Random(0), demo_teachers=["second"])
    assert pool.files == [paths[1]]
    assert pool.games[0].style == 2


def test_singleton_gets_empty_probability_mass():
    logits = torch.tensor([[0., -1., 5.]])
    eligible = torch.tensor([[True, True, False]])
    choices = torch.tensor([[True, False, False], [False, True, False], [True, True, False]])
    p = _selection_log_prob(logits.expand(3, -1), eligible.expand(3, -1), choices).exp()
    assert float(p.sum()) == pytest.approx(1)
    # Unit 0 alone: drawn directly, or nobody drawn and it takes the order (it is 1 logit better).
    alone, nobody = 0.5 * float(torch.sigmoid(torch.tensor(1.))), 0.5 * float(torch.sigmoid(torch.tensor(1.)))
    assert float(p[0]) == pytest.approx(alone + nobody * float(torch.sigmoid(torch.tensor(FALLBACK_SHARPNESS))))


def test_selection_log_prob_survives_a_tie_breaking_the_other_way():
    """Two larvae tied to within rounding: the probability of having picked one of them
    must not jump when training sees the other one ahead."""
    eligible, chosen = torch.tensor([[True, True, True]]), torch.tensor([[True, False, False]])
    played = _selection_log_prob(torch.tensor([[-1.00, -1.01, -1.02]]), eligible, chosen)
    trained = _selection_log_prob(torch.tensor([[-1.01, -1.00, -1.02]]), eligible, chosen)
    assert abs(float(played - trained)) < 0.05


def test_failed_games_do_not_consume_rounds_or_retry_forever():
    trainer = train.Trainer.__new__(train.Trainer)
    trainer.round_num = 19
    trainer.consecutive_failures = 0
    trainer.tracker = Mock()
    slot = SimpleNamespace(agent=Mock())
    game = SimpleNamespace(map_name="test", matchup=SimpleNamespace(name="test"))
    for _ in range(2):
        trainer.finish_game(slot, game, None)
    with pytest.raises(RuntimeError, match="consecutive"):
        trainer.finish_game(slot, game, None)
    assert trainer.round_num == 19
    assert slot.agent.rollout_buffer.drop_unfinished.call_count == 3


def test_gate_is_per_opponent_and_ties_are_not_wins():
    results = [("none", "Easy Random", "A", "Victory", 10),
               ("none", "Medium Random", "A", "Tie", 30)]
    assert pretrain.passes_gate(results, {"Easy": 1})
    assert not pretrain.passes_gate(results, {"Easy": 1, "Medium": 1})


def test_dagger_saves_expert_labels_but_only_student_acts(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from sc2.ids.ability_id import AbilityId
    from hannibal.actions import Command, ABILITY_INDEX
    from hannibal.demos import Demo, DemoRecorder
    from hannibal.teachers import Teacher
    from test_actions import _run_step, _Spy, LARVA_A

    class Expert(Teacher):
        def decide(self):
            return [Command(AbilityId.LARVATRAIN_DRONE, (LARVA_A,))]

    recorder = DemoRecorder(tmp_path, "expert", held_out=0)
    recorder.start()
    expert = Expert(recorder=recorder)
    expert.student = SimpleNamespace(act=AsyncMock())
    spy = _Spy()
    _run_step(monkeypatch, expert, spy)
    expert.student.act.assert_awaited_once()
    assert not spy.executed
    demo = Demo(recorder.finish("Tie"))
    assert demo.arrays["ability"][0, 0] == ABILITY_INDEX[AbilityId.LARVATRAIN_DRONE]
