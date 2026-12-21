"""The shaped reward (Scaffold._shaped_reward and the methods it uses) and how StarAgent
hands it out: each step's reward lands on that step, and a game's last step gets the
result, with nothing of the shaping paid back. No game and no GPU."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sc2.data import Result

from hannibal.agent import LOSS_REWARD, TIE_REWARD, WIN_REWARD
from hannibal.scaffold import ARMY_VALUE_CAP, ECONOMY_KILL_BONUS, TRADE_SCALE, TRADE_STEP_CLIP, Scaffold, _lost_value
# pytest puts tests/ on sys.path, so test_model.py imports as test_model.
from test_model import make_agent, make_obs  # pyright: ignore[reportImplicitRelativeImport]

# The metrics the reward reads (Scaffold._collect_metrics), in a one-base mid game.
BASE = {
    "worker_supply": 20.0, "idle_workers": 0.0, "hatcheries": 1.0, "army_value": 500.0,
    "tech_level": 0.0, "bank": 200.0, "supply_blocked": 0.0, "enemy_near_base": 0.0,
    "value_killed": 0.0, "value_killed_economy": 0.0, "value_lost": 0.0,
}
POTENTIAL_WEIGHTS = ("workers", "townhalls", "army", "tech", "base_safety", "spending", "supply")


def metrics(**changes: float) -> dict[str, float]:
    return {**BASE, **changes}


def random_game(rng, observations):
    """The metrics of a made-up game's observations, each a small step from the one before."""
    current = dict(BASE)
    game = [dict(current)]
    for _ in range(observations - 1):
        rare = int(rng.choice([-1, 0, 0, 0, 0, 0, 0, 0, 0, 1]))
        current["worker_supply"] = max(0.0, current["worker_supply"] + rng.integers(-2, 3))
        current["idle_workers"] = float(rng.integers(0, 3))
        current["hatcheries"] = max(0.0, current["hatcheries"] + rare)
        current["army_value"] = max(0.0, current["army_value"] + rng.normal(0.0, 100.0))
        current["tech_level"] = min(2.0, max(0.0, current["tech_level"] - rare))
        current["bank"] = max(0.0, current["bank"] + rng.normal(0.0, 100.0))
        current["supply_blocked"] = float(rng.random() < 0.1)
        current["enemy_near_base"] = max(0.0, current["enemy_near_base"] + rng.integers(-2, 3))
        killed = float(rng.choice([0, 0, 0, 50, 100]))
        current["value_killed"] += killed
        current["value_killed_economy"] += killed * float(rng.random() < 0.3)
        current["value_lost"] += float(rng.choice([0, 0, 0, 50, 100]))
        game.append(dict(current))
    return game


def step_rewards(scaffold, game, monkeypatch):
    """The step rewards of a game whose observations have these metrics, handed out as
    StarAgent does: each observation settles the step before it."""
    observations = iter(game)
    monkeypatch.setattr(scaffold, "_collect_metrics", lambda: next(observations))
    monkeypatch.setattr(scaffold, "_sync_cumulative_score_fallback", lambda: None)
    rewards = [scaffold._compute_step_reward() for _ in game]
    assert rewards[0] == 0.0            # the first observation ends no step
    return rewards[1:]


def test_a_games_shaping_adds_up_to_its_progress(monkeypatch):
    """Progress shaping, with no discount inside it and nothing paid back at the end: a
    game's shaping adds up to Φ(end) - Φ(start), whatever happens in between, so it
    doesn't depend on how long the game takes. (Kills also make up for the army term,
    see test_an_even_army_trade_nets_nothing.)"""
    rng = np.random.default_rng(0)
    for _ in range(20):
        scaffold = Scaffold(reward_weights={"trade": 0.0})
        game = random_game(rng, int(rng.integers(2, 300)))
        rewards = step_rewards(scaffold, game, monkeypatch)
        progress = scaffold._potential(game[-1]) - scaffold._potential(game[0])
        kills = scaffold._reward_weights["army"] / ARMY_VALUE_CAP * game[-1]["value_killed"]
        assert sum(rewards) == pytest.approx(progress + kills, abs=1e-9)


def test_trade_rewards_are_linear_in_the_trade(monkeypatch):
    """A step's trade reward is its trade over TRADE_SCALE, workers and townhalls destroyed
    counting extra; unclipped steps add up to the game's trade, so late fights count as
    much as early ones."""
    scaffold = Scaffold(reward_weights=dict.fromkeys(POTENTIAL_WEIGHTS, 0.0))
    game = random_game(np.random.default_rng(1), 400)
    rewards = step_rewards(scaffold, game, monkeypatch)
    last = game[-1]
    trade = last["value_killed"] + ECONOMY_KILL_BONUS * last["value_killed_economy"] - last["value_lost"]
    assert sum(rewards) == pytest.approx(trade / TRADE_SCALE)
    assert scaffold._trade_reward(metrics(value_killed=1e5), metrics(value_killed=4e5)) == TRADE_STEP_CLIP
    late = scaffold._trade_reward(metrics(value_killed=10000.0), metrics(value_killed=10400.0))
    early = scaffold._trade_reward(metrics(), metrics(value_killed=400.0))
    assert late == pytest.approx(early)
    assert early > 0


def test_an_even_army_trade_nets_nothing():
    """Losing army lowers Φ's army term; kills make up for it, so an even trade is neutral
    and a good one pays."""
    scaffold = Scaffold()
    before = metrics(army_value=3000.0)
    even = metrics(army_value=2000.0, value_lost=1000.0, value_killed=1000.0)
    good = metrics(army_value=2000.0, value_lost=1000.0, value_killed=2000.0)
    assert scaffold._shaped_reward(before, even) == pytest.approx(0.0, abs=1e-9)
    assert scaffold._shaped_reward(before, good) > 0


def test_the_result_outweighs_all_the_shaping():
    scaffold = Scaffold()
    potential_max = sum(scaffold._reward_weights[name] for name in POTENTIAL_WEIGHTS)
    assert potential_max < WIN_REWARD
    assert LOSS_REWARD < TIE_REWARD < 0 < WIN_REWARD
    assert TIE_REWARD - LOSS_REWARD < potential_max, "a tie is not worth much more than a loss"


@pytest.mark.parametrize("scale", [0.0, 1.0, 1000.0])
def test_potential_terms_run_from_0_to_1(scale):
    values = {key: value * scale for key, value in BASE.items()}
    values["supply_blocked"] = min(1.0, values["supply_blocked"])
    terms = Scaffold()._potential_terms(values)
    assert terms.keys() == set(POTENTIAL_WEIGHTS)
    assert all(0.0 <= term <= 1.0 for term in terms.values())


def test_base_safety_scales_with_the_bases():
    terms = Scaffold()._potential_terms
    assert terms(metrics(hatcheries=4.0))["base_safety"] == 1.0
    assert terms(metrics(hatcheries=4.0, enemy_near_base=10.0))["base_safety"] == 0.5
    assert terms(metrics(hatcheries=2.0, enemy_near_base=10.0))["base_safety"] == 0.25
    assert terms(metrics(hatcheries=0.0))["base_safety"] == 0.0


def test_losing_an_attacked_base_never_pays():
    """Enemies at our natural, then the natural falls and they leave: Φ must go down."""
    scaffold = Scaffold()
    attacked = metrics(hatcheries=2.0, enemy_near_base=12.0)
    fallen = metrics(hatcheries=1.0, enemy_near_base=0.0, value_lost=300.0)
    assert scaffold._potential(fallen) < scaffold._potential(attacked)
    assert scaffold._shaped_reward(attacked, fallen) < 0


def test_idle_drones_float_and_supply_blocks_cost():
    scaffold = Scaffold()
    assert scaffold._shaped_reward(metrics(), metrics(idle_workers=4.0)) < 0
    assert scaffold._shaped_reward(metrics(), metrics(bank=1200.0)) < 0
    assert scaffold._shaped_reward(metrics(), metrics(supply_blocked=1.0)) < 0
    # Spending the bank on drones pays twice: the drones work and the bank shrinks.
    assert scaffold._shaped_reward(metrics(bank=1000.0), metrics(bank=500.0, worker_supply=30.0)) > 0


def test_reward_weights_override_the_defaults():
    assert Scaffold(reward_weights={"trade": 0.5})._reward_weights["trade"] == 0.5
    with pytest.raises(ValueError, match="damage_dealt"):
        Scaffold(reward_weights={"damage_dealt": 0.02})


@pytest.mark.parametrize("result, final", [(Result.Victory, WIN_REWARD), (Result.Tie, TIE_REWARD)])
def test_staragent_puts_each_reward_on_its_step(result, final, monkeypatch):
    """on_step gives the reward of the step an observation ends to that step's buffer entry,
    and on_end gives the last step the result alone. shaping_scale scales the shaping, not
    the result. The finished game stays in the buffer for the next PPO update."""
    agent = make_agent()
    agent.shaping_scale = 0.5
    game = [metrics(), metrics(worker_supply=21.0), metrics(worker_supply=21.0, value_killed=400.0)]
    observations = iter(game)
    rng = np.random.default_rng(3)

    async def every_action_legal():
        return torch.ones(agent.total_actions, dtype=torch.bool)

    async def execute(action_idx, action_params=None):
        return True

    async def no_spells():
        return 0

    def no_update(**kwargs):
        raise AssertionError("no PPO update on a game's leftover steps")

    monkeypatch.setattr(agent, "client", SimpleNamespace(game_step=1, _game_result=None), raising=False)
    monkeypatch.setattr(agent, "get_observation", lambda: make_obs(rng))
    monkeypatch.setattr(agent, "get_action_mask", every_action_legal)
    monkeypatch.setattr(agent, "_execute_action", execute)
    monkeypatch.setattr(agent, "cast_spells", no_spells)
    monkeypatch.setattr(agent, "_collect_metrics", lambda: next(observations))
    monkeypatch.setattr(agent, "_sync_cumulative_score_fallback", lambda: None)
    monkeypatch.setattr(agent, "ppo_update", no_update)

    async def play():
        await agent.on_start()
        for iteration in range(len(game)):
            await agent.on_step(iteration)
        await agent.on_end(result)

    asyncio.run(play())

    assert [float(r) for r in agent.rollout_buffer.rewards] == pytest.approx([
        0.5 * agent._shaped_reward(game[0], game[1]),
        0.5 * agent._shaped_reward(game[1], game[2]),
        final,
    ])
    assert [float(d) for d in agent.rollout_buffer.dones] == [0.0, 0.0, 1.0]
    assert agent._episode_stats["env/final_reward"] == final
    assert agent._episode_stats["env/final_potential"] == pytest.approx(agent._potential(game[2]))
    assert agent._episode_stats["env/trade_balance"] == 400.0


def _score(**categories):
    """The game's score message with these army or technology values, as python-sc2 reads it."""
    from s2clientprotocol import score_pb2
    from sc2.score import ScoreDetails

    message = score_pb2.Score()
    for name, value in categories.items():
        counter, category = name.rsplit("_", 1)
        setattr(getattr(message.score_details, counter), category, value)
    return ScoreDetails(message)


def test_exploded_banelings_and_cancelled_buildings_are_losses():
    """The numbers are from a real game (tests/reward_check.py)."""
    # 8 banelings exploded on marines: all of it is in friendly_fire, none in lost.
    assert _lost_value(_score(friendly_fire_minerals_army=350, friendly_fire_vespene_army=175)) == 525
    # An evolution chamber cancelled: lost goes down by the refund.
    cancelled = _score(lost_minerals_technology=-107, friendly_fire_minerals_technology=125)
    assert _lost_value(cancelled) == 18
    assert _lost_value(cancelled, ("army", "economy")) == 0
    scaffold = Scaffold()
    before, after = dict(BASE), dict(BASE, value_lost=BASE["value_lost"] + _lost_value(cancelled))
    assert scaffold._trade_reward(before, after) < 0
