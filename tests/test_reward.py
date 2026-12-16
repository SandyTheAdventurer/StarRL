"""The shaped reward (Scaffold._shaped_reward and the methods it uses) and how StarAgent
hands it out: each step's reward lands on that step, and a game's last step gets the
result and pays the potential back. No game and no GPU."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sc2.data import Result

from hannibal.agent import WIN_REWARD
from hannibal.scaffold import Scaffold
# pytest puts tests/ on sys.path, so test_model.py imports as test_model.
from test_model import make_agent, make_obs  # pyright: ignore[reportImplicitRelativeImport]

# The metrics the reward reads (Scaffold._collect_metrics), in a one-base mid game.
BASE = {
    "worker_supply": 20.0, "collection_rate": 900.0, "hatcheries": 1.0, "army_supply": 10.0,
    "tech_buildings": 1.0, "enemy_near_base": 0.0, "value_killed": 0.0, "value_lost": 0.0,
}
POTENTIAL_WEIGHTS = ("workers", "income", "townhalls", "army", "tech", "base_safety")


def metrics(**changes: float) -> dict[str, float]:
    return {**BASE, **changes}


def random_game(rng, observations):
    """The metrics of a made-up game's observations, each a small step from the one before."""
    current = dict(BASE)
    game = [dict(current)]
    for _ in range(observations - 1):
        rare = int(rng.choice([-1, 0, 0, 0, 0, 0, 0, 0, 0, 1]))
        current["worker_supply"] = max(0.0, current["worker_supply"] + rng.integers(-2, 3))
        current["collection_rate"] = max(0.0, current["collection_rate"] + rng.normal(0.0, 50.0))
        current["hatcheries"] = max(0.0, current["hatcheries"] + rare)
        current["army_supply"] = max(0.0, current["army_supply"] + rng.integers(-3, 4))
        current["tech_buildings"] = min(12.0, max(0.0, current["tech_buildings"] - rare))
        current["enemy_near_base"] = max(0.0, current["enemy_near_base"] + rng.integers(-2, 3))
        current["value_killed"] += float(rng.choice([0, 0, 0, 50, 100]))
        current["value_lost"] += float(rng.choice([0, 0, 0, 50, 100]))
        game.append(dict(current))
    return game


def step_rewards(scaffold, game, monkeypatch):
    """The step rewards of a game whose observations have these metrics, handed out as
    StarAgent does: each observation settles the step before it, and _terminal_shaping
    the last step."""
    observations = iter(game)
    monkeypatch.setattr(scaffold, "_collect_metrics", lambda: next(observations))
    monkeypatch.setattr(scaffold, "_sync_cumulative_score_fallback", lambda: None)
    rewards = [scaffold._compute_step_reward() for _ in game]
    assert rewards[0] == 0.0            # the first observation ends no step
    return rewards[1:] + [scaffold._terminal_shaping()]


@pytest.mark.parametrize("gamma", [1.0, 0.999])
def test_a_games_shaping_adds_up_to_minus_its_first_potential(gamma, monkeypatch):
    """Potential-based shaping with potential 0 at the end of a game: whatever happens in
    it, a game's discounted shaping is -Φ of its first observation."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        scaffold = Scaffold(reward_weights={"trade": 0.0})
        scaffold.gamma = gamma
        game = random_game(rng, int(rng.integers(2, 300)))
        rewards = step_rewards(scaffold, game, monkeypatch)
        discounted = sum(gamma ** t * reward for t, reward in enumerate(rewards))
        assert discounted == pytest.approx(-scaffold._potential(game[0]), abs=1e-9)


def test_trade_rewards_add_up_to_the_trade_at_the_end(monkeypatch):
    """The trade term stays: a game's trade rewards add up to the trade term of its last
    observation, which the trade weight bounds."""
    scaffold = Scaffold(reward_weights=dict.fromkeys(POTENTIAL_WEIGHTS, 0.0))
    game = random_game(np.random.default_rng(1), 400)
    rewards = step_rewards(scaffold, game, monkeypatch)
    assert sum(rewards) == pytest.approx(scaffold._trade(game[-1]))
    assert abs(scaffold._trade(game[-1])) < scaffold._reward_weights["trade"]


@pytest.mark.parametrize("scale", [0.0, 1.0, 1000.0])
def test_potential_terms_run_from_0_to_1(scale):
    terms = Scaffold()._potential_terms({key: value * scale for key, value in BASE.items()})
    assert terms.keys() == set(POTENTIAL_WEIGHTS)
    assert all(0.0 <= term <= 1.0 for term in terms.values())


def test_base_safety_needs_a_townhall():
    terms = Scaffold()._potential_terms
    assert terms(metrics(enemy_near_base=0.0))["base_safety"] == 1.0
    assert terms(metrics(enemy_near_base=15.0))["base_safety"] == 0.5
    assert terms(metrics(enemy_near_base=50.0))["base_safety"] == 0.0
    assert terms(metrics(hatcheries=0.0))["base_safety"] == 0.0


def test_income_term_smooths_the_games_estimate():
    """The game's income estimate jumps 28 a minute at a time, back and forth, as workers
    return cargo. The income term follows its average, so a jump pays next to nothing."""
    bot = Scaffold()
    bot.reset_cumulative_stats()

    def observe(game_loop, rate):
        score = SimpleNamespace(collection_rate_minerals=rate, collection_rate_vespene=0.0)
        bot.state = SimpleNamespace(score=score, game_loop=game_loop)
        return bot._update_collection_ema()

    values = [observe(4 * step, 700.0 + 28.0 * (step % 2)) for step in range(600)]  # ~107 s
    assert values[-1] == pytest.approx(714.0, abs=2.0)
    assert max(abs(b - a) for a, b in zip(values[300:], values[301:])) < 1.0
    assert observe(4 * 599, 5000.0) == values[-1]        # once per game loop
    assert observe(0, 0.0) == 0.0                        # a new game starts over


def test_reward_weights_override_the_defaults():
    assert Scaffold(reward_weights={"trade": 0.5})._reward_weights["trade"] == 0.5
    with pytest.raises(ValueError, match="damage_dealt"):
        Scaffold(reward_weights={"damage_dealt": 0.02})


def test_staragent_puts_each_reward_on_its_step(monkeypatch):
    """on_step gives the reward of the step an observation ends to that step's buffer entry,
    and on_end gives the last step the result plus -Φ of its observation. shaping_scale
    scales all but the result."""
    agent = make_agent()
    agent.shaping_scale = 0.5
    game = [metrics(), metrics(worker_supply=21.0), metrics(worker_supply=21.0, value_killed=400.0)]
    observations = iter(game)
    rng = np.random.default_rng(3)

    async def every_action_legal():
        return torch.ones(agent.total_actions, dtype=torch.bool)

    async def execute(action_idx, action_params=None):
        return True

    seen = {}

    def ppo_update(**kwargs):
        seen["rewards"] = [float(r) for r in agent.rollout_buffer.rewards]
        seen["dones"] = [float(d) for d in agent.rollout_buffer.dones]

    monkeypatch.setattr(agent, "client", SimpleNamespace(game_step=1, _game_result=None), raising=False)
    monkeypatch.setattr(agent, "get_observation", lambda: make_obs(rng))
    monkeypatch.setattr(agent, "get_action_mask", every_action_legal)
    monkeypatch.setattr(agent, "_execute_action", execute)

    async def no_spells():
        return 0

    monkeypatch.setattr(agent, "cast_spells", no_spells)
    monkeypatch.setattr(agent, "_collect_metrics", lambda: next(observations))
    monkeypatch.setattr(agent, "_sync_cumulative_score_fallback", lambda: None)
    monkeypatch.setattr(agent, "ppo_update", ppo_update)

    async def play():
        await agent.on_start()
        for iteration in range(len(game)):
            await agent.on_step(iteration)
        await agent.on_end(Result.Victory)

    asyncio.run(play())

    assert seen["rewards"] == pytest.approx([
        0.5 * agent._shaped_reward(game[0], game[1]),
        0.5 * agent._shaped_reward(game[1], game[2]),
        WIN_REWARD - 0.5 * agent._potential(game[2]),
    ])
    assert seen["dones"] == [0.0, 0.0, 1.0]
    assert agent._episode_stats["env/final_reward"] == WIN_REWARD
    assert agent._episode_stats["env/final_potential"] == pytest.approx(agent._potential(game[2]))
    assert agent._episode_stats["env/trade_balance"] == 400.0
