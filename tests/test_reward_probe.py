"""The reward probe's offline mode, which scores made-up steps with Scaffold's own reward.
No game and no GPU."""

import math

from hannibal.scaffold import Scaffold
from tools.reward_probe import OFFLINE_SCENARIOS, score_scenarios


def test_offline_scenarios_use_scaffolds_reward():
    names = [name for name, *_ in OFFLINE_SCENARIOS]
    rewards = dict(zip(names, score_scenarios(Scaffold()), strict=True))
    assert all(math.isfinite(reward) and -3.0 <= reward <= 3.0 for reward in rewards.values())
    assert rewards["nothing changes"] == 0.0
    assert rewards["+1 drone"] > 0 > rewards["4 drones lost"]
    assert rewards["the chosen action failed"] < 0
    assert rewards["500 damage dealt (clipped)"] == 3.0
