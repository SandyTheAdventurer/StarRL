"""The reward probe's offline mode, which scores made-up steps with Scaffold's own reward.
No game and no GPU."""

import math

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
    assert rewards["10 supply lost for 1000"] > 0 > rewards["10 supply lost for 500"] > rewards["10 supply lost for 200"]
    assert rewards["last hatchery destroyed"] == min(rewards.values())


def test_every_reward_weight_has_a_scenario():
    assert weights_no_scenario_uses(Scaffold()) == []
