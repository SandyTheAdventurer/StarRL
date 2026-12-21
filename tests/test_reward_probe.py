"""The reward probe's offline mode, which scores made-up steps with Scaffold's own reward.
No game and no GPU."""

import math

import pytest

from hannibal.scaffold import Scaffold
from tools.reward_probe import (
    OFFLINE_SCENARIOS,
    score_scenarios,
    weights_no_scenario_uses,
)


def test_offline_scenarios_use_scaffolds_reward():
    names = [name for name, _changes in OFFLINE_SCENARIOS]
    rewards = dict(zip(names, score_scenarios(Scaffold()), strict=True))
    assert all(math.isfinite(reward) and -3.0 < reward < 3.0 for reward in rewards.values())
    assert rewards["nothing changes"] == 0.0
    assert rewards["drone ordered"] > 0 > rewards["4 drones lost"]
    assert rewards["4 enemy workers killed"] > 0
    assert rewards["army worth 1000 lost for 2000"] > 0 > rewards["army worth 1000 lost for 400"]
    assert rewards["army worth 1000 lost for 1000"] == pytest.approx(0.0, abs=1e-9)   # an even trade
    assert rewards["1000 resources banked"] < 0 and rewards["supply blocked"] < 0 and rewards["4 drones go idle"] < 0
    # Losing the last base is the worst step short of a lopsided fight.
    fights = {name for name in rewards if name.startswith("army worth")}
    assert rewards["last hatchery destroyed"] == min(r for name, r in rewards.items() if name not in fights)


def test_every_reward_weight_has_a_scenario():
    assert weights_no_scenario_uses(Scaffold()) == []
