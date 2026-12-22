"""Games in processes of their own (hannibal/actors.py), with a stand-in for the game."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hannibal.actors import (
    GAME_INFO_EVERY, ActorAgent, Collector, RemoteAgent, _ask_game_info_less, fill_from_fragments, network_vector,
    pack_fragment,
)
from hannibal.command_net import CommandNet
from hannibal.rl5 import CommandAgent
from test_rl5 import SMALL, fill  # pyright: ignore[reportImplicitRelativeImport]


@pytest.fixture
def settings(tmp_path):
    torch.manual_seed(2)
    path = tmp_path / "imitation.pt"
    torch.save({"net": CommandNet(SMALL).state_dict(), "net_cfg": SMALL.__dict__, "teachers": ["macro_hlb"]}, path)
    return dict(init_from=str(path), device="cpu", rollout_size=48, minibatch_size=16, seq_len=8,
                critic_warmup_updates=0, ppo_epochs=1, lr=1e-3, precision="fp32", target_kl=None)


def test_fragments_train_like_the_rollouts_they_came_from(settings):
    """One update on two fragments uses each one's own bootstrap and never joins them."""
    sent = []
    actor = ActorAgent(sent.append, **settings)
    assert actor.optimizer is None and actor.ref_net is None and actor.train_mode
    for seed, bootstrap in ((1, 5.0), (2, -5.0)):
        fill(actor, 20, seed=seed)
        actor.ppo_update(bootstrap)
        assert len(actor.rollout_buffer) == 0
    fragments = [m[1] for m in sent]
    learner = CommandAgent(**settings)
    segments = fill_from_fragments(learner.rollout_buffer, fragments)
    assert segments == [(20, 5.0), (20, -5.0)] and len(learner.rollout_buffer) == 40
    fill(actor, 20, seed=2)
    for got, played in zip(learner.rollout_buffer.steps[20:], actor.rollout_buffer.steps):
        for key, value in played.items():
            assert np.array_equal(got[key], value) and got[key].dtype == np.asarray(value).dtype, key
    stats = learner.ppo_update(0.0, segments)
    assert abs(stats["ppo/kl_at_start"]) < 1e-3     # scored as they were played

    # The mean return equals that of the two rollouts taken apart.
    from hannibal.rl5 import gae
    apart = [gae(np.array(f["rewards"]), np.array(f["values"]), np.array(f["dones"]), f["bootstrap"],
                 learner.gamma, learner.lam)[1] for f in fragments]
    assert stats["ppo/return_mean"] == pytest.approx(np.concatenate(apart).mean())
    with pytest.raises(ValueError, match="add up"):
        fill(learner, 8)
        learner.ppo_update(0.0, [(5, 0.0)])


def test_actor_takes_over_new_weights(settings):
    actor = ActorAgent(lambda _: None, **settings)
    other = CommandAgent(**settings)
    with torch.no_grad():
        for p in other.net.parameters():
            p.add_(0.1)
    actor.latest = network_vector(other.net)
    actor.take_weights()
    assert all(torch.equal(a, b) for a, b in zip(actor.net.parameters(), other.net.parameters()))
    assert actor.latest is None


def test_game_info_is_asked_for_less_often():
    asked = []

    async def ask(**request):
        asked.append(next(iter(request)))
        return len(asked)

    client = SimpleNamespace(_execute=ask)
    _ask_game_info_less(client)

    async def steps():
        for _ in range(2 * GAME_INFO_EVERY):
            await client._execute(observation=1)
            await client._execute(game_info=1)

    asyncio.run(steps())
    assert asked.count("observation") == 2 * GAME_INFO_EVERY and asked.count("game_info") == 2


# Stand-ins that run in the other process.

def fake_opponent(matchup, slot):
    assert slot.scipio is None
    return matchup


async def fake_play(map_name, players, time_limit):
    agent = players[0].ai
    if map_name == "crash":
        fill(agent, 5)
        agent.rollout_buffer.dones[:] = [0.0] * 5
        return None
    if map_name == "die":
        import os
        os._exit(3)
    for _ in range(500):                            # the weights arrive in a thread
        if agent.latest is not None:
            break
        await asyncio.sleep(0.01)
    agent.take_weights()
    fill(agent, 24, seed=int(time_limit))
    agent.ppo_update(0.0)
    agent.get_performance_metrics = lambda: {"weights": float(network_vector(agent.net).sum())}
    return 1.0


def test_play_train_and_send_back_with_a_real_process(settings):
    async def run():
        learner = CommandAgent(**settings)
        agents: list[RemoteAgent] = []
        collector = Collector(learner, agents)
        remote = RemoteAgent(learner, settings, fake_opponent, fake_play, collector.add)
        agents.append(remote)
        try:
            remote.start_reading()
            collector.broadcast()
            remote.apply_curriculum(shaping_scale=0.5, ent_coef=0.01, gamma=0.99)
            before = float(network_vector(learner.net).sum())
            assert await remote.play("foe", "map", 1) == 1.0
            assert remote.get_performance_metrics()["weights"] == pytest.approx(before, rel=1e-5)
            assert learner._shared.ppo_updates_total == 0       # 24 of 48 steps
            assert await remote.play("foe", "crash", 1) is None
            collector.broadcast()
            assert await remote.play("foe", "map", 2) == 1.0
            await collector.task
            assert learner._shared.ppo_updates_total == 1 and learner.gamma == 0.99
            stats = remote.pop_stats()
            assert stats["ppo/rollout_steps"] == 48 and stats["ppo/gradient_steps"] > 0
            after = float(network_vector(learner.net).sum())
            assert after != before
            assert await remote.play("foe", "map", 3) == 1.0     # with the weights the update sent
            assert remote.get_performance_metrics()["weights"] == pytest.approx(after, rel=1e-5)
            with pytest.raises(RuntimeError, match="died"):
                await remote.play("foe", "die", 1)
        finally:
            await collector.close()
        assert not remote.process.is_alive()

    asyncio.run(run())
