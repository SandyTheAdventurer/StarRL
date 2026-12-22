"""The handover slider (hannibal/handover.py), and what a handed-over game records."""

import asyncio
import random
from types import SimpleNamespace

import numpy as np
import pytest
from sc2.data import Result

from hannibal.handover import Handovers
from hannibal.playing import Decision, Player


def make(**settings) -> Handovers:
    return Handovers(**{"start": {"macro_hlb": 6.0, "roach_timing": 1.0}, "window": 4, **settings})


def test_sliders_move_with_the_score():
    h = make()
    assert [h.record("macro_hlb", 6.0, 1.0) for _ in range(4)] == [None, None, None, 5.5]
    assert h.win_rate("macro_hlb") is None and h.sliders["roach_timing"].minute == 1.0
    assert h.record("macro_hlb", 6.3, 1.0) is None and h.win_rate("macro_hlb") is None      # from before it moved
    assert [h.record("macro_hlb", 5.5, r) for r in (1.0, 0.0, 1.0, 0.0, 1.0)] == [None] * 5       # stays in between
    for _ in range(3):
        moved = h.record("macro_hlb", 5.5, 0.0)
    assert moved is None and h.sliders["macro_hlb"].minute == 6.0


def test_sliders_stay_in_bounds():
    h = make(window=1)
    for _ in range(5):
        h.record("roach_timing", h.sliders["roach_timing"].minute, 1.0)
        h.record("macro_hlb", h.sliders["macro_hlb"].minute, 0.0)
    assert h.sliders["roach_timing"].minute == 0.0 and h.sliders["macro_hlb"].minute == 8.0
    rng = random.Random(0)
    drawn = [h.sample(rng) for _ in range(2000)]
    assert 0.45 < sum(d is not None for d in drawn) / 2000 < 0.55
    assert {d[1] for d in drawn if d and d[0] == "roach_timing"} == {0.0}
    minutes = [d[1] for d in drawn if d and d[0] == "macro_hlb"]
    assert 7.5 <= min(minutes) < 7.6 and 8.4 < max(minutes) <= 8.5


def test_settings_and_state():
    h = make()
    h.record("macro_hlb", 6.0, 1.0)
    h.sliders["roach_timing"].minute = 0.5
    again = make()
    again.load_state_dict(h.state_dict())
    assert again.state_dict() == h.state_dict()
    assert Handovers.from_config({}, []) is None
    with pytest.raises(ValueError, match="teachers"):
        Handovers.from_config({"handover": {"start": {"nobody": 3.0}}}, ["macro_hlb"])
    with pytest.raises(ValueError, match="settings"):
        Handovers.from_config({"handover": {"start": {}, "windw": 3}}, [])


def test_rewards_before_the_handover_are_not_the_models():
    class Quiet(Player):
        teachers, d_core = [], 4

        def decide(self, observation, available, packed):
            return Decision([], -0.1, 0.0)

    player = Quiet(train_mode=True, seed=0)
    player.shaping_scale = 0.5
    player.set_style(0)
    seen = SimpleNamespace(spatial=np.zeros((1, 2, 2)), scalars=np.zeros(2), entities=np.zeros((2, 2)))
    context = SimpleNamespace(availability_bits=lambda: np.zeros((2, 8), dtype=bool), grid=None)
    bot = SimpleNamespace(_prev_metrics={}, final_potential=lambda: 0.0, time=600.0)
    for reward in (99.0, 2.0, 4.0):         # the first was earned by the teacher's last orders
        asyncio.run(player.play_step(bot, seen, context, reward))
    player.finish(bot, Result.Victory)
    assert player.rollout_buffer.rewards == [1.0, 2.0, 10.0] and player.rollout_buffer.dones == [0.0, 0.0, 1.0]
    # A game that ends before the handover leaves the earlier games' steps alone.
    player._reset_game()
    player.finish(bot, Result.Defeat)
    assert player.rollout_buffer.rewards == [1.0, 2.0, 10.0]
