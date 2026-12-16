"""Checks of what running games in parallel rests on: agents that share one learner's
network, and the python-sc2 patches in hannibal/games.py. No game and no GPU."""

import asyncio
import subprocess

import pytest
import torch
from sc2 import sc2process

from hannibal import games
from hannibal.agent import CHECKPOINT_MODULES

# pytest puts tests/ on sys.path, so test_model.py imports as test_model.
from test_model import fill_rollout, make_agent  # pyright: ignore[reportImplicitRelativeImport]


def test_an_actor_trains_the_learners_network():
    learner = make_agent(seed=0)
    actor = make_agent(seed=1)
    actor.share_learner(learner)
    for name in CHECKPOINT_MODULES:
        assert getattr(actor, name) is getattr(learner, name)
    assert actor.optimizer is learner.optimizer and actor.return_rms is learner.return_rms

    before = [p.detach().clone() for p in learner.params]
    fill_rollout(actor, 128, done_at={60})
    assert len(learner.rollout_buffer) == 0          # each agent keeps its own steps
    actor.ppo_update(epochs=1, bootstrap_value=torch.tensor(0.0), minibatch_size=128)
    assert any(not torch.equal(b, p) for b, p in zip(before, learner.params))
    assert learner._ppo_updates_total == 1           # the LR warmup counts every agent's updates
    learner._ppo_updates_total = 9
    assert actor._ppo_updates_total == 9


def test_shared_agents_keep_their_own_game_state():
    learner = make_agent(seed=0)
    actor = make_agent(seed=1)
    actor.share_learner(learner)
    actor.apply_curriculum(shaping_scale=0.5, ent_coef=0.01, gamma=0.9995)
    assert learner.gamma != actor.gamma and learner.shaping_scale == 1.0
    actor.lstm_state[0].fill_(1.0)
    assert not learner.lstm_state[0].any()
    fill_rollout(actor, 8)
    assert actor.pop_stats() == {} and learner.pop_stats() == {}


def test_only_training_agents_share_a_network():
    with pytest.raises(ValueError, match="training"):
        make_agent(train_mode=False).share_learner(make_agent())


@pytest.fixture
def patched_sc2(monkeypatch):
    """allow_concurrent_games(), undone after the test."""
    monkeypatch.setattr(games, "_applied", False)
    monkeypatch.setattr(sc2process.SC2Process, "__aenter__", sc2process.SC2Process.__aenter__)
    monkeypatch.setattr(sc2process.SC2Process, "__aexit__", sc2process.SC2Process.__aexit__)
    monkeypatch.setattr(sc2process, "subprocess", sc2process.subprocess)
    monkeypatch.setattr(sc2process.KillSwitch, "_to_kill", [])
    games.allow_concurrent_games()
    games.allow_concurrent_games()   # a second call changes nothing


def test_sc2_starts_out_of_reach_of_ctrl_c(patched_sc2):
    del patched_sc2
    assert sc2process.subprocess.Popen is games._OwnSessionPopen
    assert subprocess.Popen is not games._OwnSessionPopen   # the rest of the program is untouched
    assert sc2process.subprocess.DEVNULL == subprocess.DEVNULL
    with games._OwnSessionPopen(["true"]) as process:
        assert process.wait() == 0


class FakeProcess:
    def __init__(self):
        self.closed = False
        self.cleaned = False

    async def _close_connection(self):
        self.closed = True

    def _clean(self, verbose=True):
        del verbose
        self.cleaned = True


def test_a_game_ending_leaves_the_other_games_running(patched_sc2):
    del patched_sc2
    ending, other = FakeProcess(), FakeProcess()
    sc2process.KillSwitch.add(ending)
    sc2process.KillSwitch.add(other)
    asyncio.run(sc2process.SC2Process.__aexit__(ending))  # pyright: ignore[reportArgumentType]
    assert ending.closed and ending.cleaned
    assert not other.cleaned
    assert sc2process.KillSwitch._to_kill == [other]

    games.kill_all_games()
    assert other.cleaned and sc2process.KillSwitch._to_kill == []
