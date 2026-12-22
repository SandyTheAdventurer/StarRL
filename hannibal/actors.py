"""Play games in processes of their own while this process trains (arch5).

Games in one process take turns on one CPU core, and all wait while the network trains.
Here each game has a process with its own copy of the network (ActorAgent). It sends its
play to the trainer in fragments of FRAGMENT_STEPS steps. The trainer updates the network
on fragments of all games together, and sends the new weights to every process, which
takes them over between two steps. Each step keeps the probability it was played with, so
steps from slightly older weights are still scored correctly.

Messages to a process:   ("weights", vector), ("game", settings), ("stop",)
Messages from a process: ("rollout", fragment), ("result", score, metrics, episode stats),
                         ("died", None), added by the reader thread when the process is gone
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import queue
import signal
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from loguru import logger
from sc2.data import Race
from sc2.player import Bot

from hannibal.games import allow_concurrent_games, kill_all_games
from hannibal.rl5 import CommandAgent, Rollout

FRAGMENT_STEPS = 1024
# Steps between requests for the game info. python-sc2 asks on every step, but only the
# pathing grid in it changes, and only when buildings or rocks appear or go.
GAME_INFO_EVERY = 8


def network_vector(net: torch.nn.Module) -> np.ndarray:
    return torch.cat([p.detach().float().flatten() for p in net.parameters()]).cpu().numpy()


@torch.no_grad()
def load_vector(net: torch.nn.Module, vector: np.ndarray) -> None:
    flat = torch.from_numpy(vector).to(next(net.parameters()).device)
    params = list(net.parameters())
    if flat.numel() != sum(p.numel() for p in params):
        raise ValueError("The weights don't fit this network")
    at = 0
    for p in params:
        p.copy_(flat[at:at + p.numel()].view_as(p))
        at += p.numel()


def pack_fragment(buf: Rollout, bootstrap: float) -> dict[str, Any]:
    return {
        "steps": {k: np.stack([s[k] for s in buf.steps]) for k in buf.steps[0]},
        "rewards": list(buf.rewards), "dones": list(buf.dones), "values": list(buf.values),
        "bootstrap": float(bootstrap),
    }


def fill_from_fragments(buf: Rollout, fragments: list[dict[str, Any]]) -> list[tuple[int, float]]:
    """Put fragments into the learner's buffer, one after another. Returns each one's
    length and bootstrap value, the segments ppo_update takes."""
    buf.reset()
    segments = []
    for f in fragments:
        n = len(f["rewards"])
        buf.steps.extend({k: v[i] for k, v in f["steps"].items()} for i in range(n))
        for name in ("rewards", "dones", "values"):
            getattr(buf, name).extend(f[name])
        segments.append((n, f["bootstrap"]))
    return segments


class ActorAgent(CommandAgent):
    """Plays and records like a training CommandAgent, but hands its rollouts to `send`
    and takes over new weights from `latest` instead of training."""

    def __init__(self, send: Callable[[Any], None], **kwargs: Any):
        super().__init__(**{**kwargs, "train_mode": False, "rollout_size": FRAGMENT_STEPS})
        self.train_mode = True          # records, without the optimizer and the reference network
        # One step at a time, full precision is faster than bf16 (17 against 25 ms).
        self.use_amp = False
        self.send = send
        self.latest: np.ndarray | None = None

    def take_weights(self) -> None:
        vector, self.latest = self.latest, None
        if vector is not None:
            load_vector(self.net, vector)

    def ppo_update(self, bootstrap: float, segments=None) -> dict[str, float]:
        del segments
        self.send(("rollout", pack_fragment(self.rollout_buffer, bootstrap)))
        self.rollout_buffer.reset()
        return {}

    async def on_start(self) -> None:
        self.take_weights()
        _ask_game_info_less(self.client)
        await super().on_start()

    async def on_step(self, iteration: int) -> None:
        self.take_weights()
        await super().on_step(iteration)


def _ask_game_info_less(client) -> None:
    ask = client._execute
    cached, age = None, 0

    async def execute(**request):
        nonlocal cached, age
        if "game_info" not in request:
            return await ask(**request)
        if cached is None or age >= GAME_INFO_EVERY:
            cached, age = await ask(**request), 0
        age += 1
        return cached

    client._execute = execute


# ----- a game's process --------------------------------------------------------------


def _actor_main(conn, agent_kwargs: dict[str, Any], make_opponent, play) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)            # Ctrl+C is the trainer's to handle

    def quit_now(*_):
        kill_all_games()
        os._exit(1)

    signal.signal(signal.SIGTERM, quit_now)
    allow_concurrent_games()
    agent = ActorAgent(conn.send, **agent_kwargs)
    slot = SimpleNamespace(scipio=None)                     # make_opponent keeps its self-play bot here
    games: queue.Queue[Any] = queue.Queue()

    def receive():
        """Always reading, so the trainer never waits to send."""
        while True:
            try:
                message = conn.recv()
            except (EOFError, OSError):
                quit_now()                                  # the trainer is gone
            if message[0] == "weights":
                agent.latest = message[1]
            else:
                games.put(message)

    threading.Thread(target=receive, daemon=True).start()
    while (message := games.get())[0] != "stop":
        g = message[1]
        agent.set_round_number(g["round"])
        agent.apply_curriculum(**g["curriculum"])
        players = [Bot(Race.Zerg, agent, name=agent.name), make_opponent(g["matchup"], slot)]
        score = asyncio.run(play(g["map"], players, g["time_limit"]))
        if score is None:
            # The crashed game's steps must not be joined to the next game's.
            agent.rollout_buffer.drop_unfinished()
            agent._pending_update = False
            agent.pop_stats()
            conn.send(("result", None, None, {}))
        else:
            conn.send(("result", score, agent.get_performance_metrics(), agent.pop_stats()))
    conn.close()
    kill_all_games()
    os._exit(0)                                             # don't wait for the reading thread


# ----- the trainer's side ------------------------------------------------------------


class RemoteAgent:
    """What train.py uses of a slot's agent, for a game in another process."""

    def __init__(self, learner: CommandAgent, agent_kwargs: dict[str, Any], make_opponent, play,
                 on_rollout: Callable[[dict[str, Any]], None]):
        self.learner = learner
        self.on_rollout = on_rollout
        self.rollout_buffer = Rollout()                     # always empty: the process has the steps
        self.gamma = learner.gamma
        self.round = 0
        self.curriculum: dict[str, Any] = {}
        self._metrics: Any = None
        self._episode_stats: dict[str, float] = {}
        self._result: asyncio.Future[float | None] | None = None
        self.dead = False
        context = mp.get_context("spawn")                   # CUDA doesn't survive a fork
        self.conn, theirs = context.Pipe()
        self.process = context.Process(
            target=_actor_main, args=(theirs, agent_kwargs, make_opponent, play), daemon=True)
        self.process.start()
        theirs.close()

    def start_reading(self) -> None:
        """Call inside the event loop."""
        loop = asyncio.get_running_loop()

        def read():
            while True:
                try:
                    message = self.conn.recv()
                except (EOFError, OSError):
                    message = ("died", None)
                try:
                    loop.call_soon_threadsafe(self._handle, message)
                except RuntimeError:                        # the loop has closed
                    return
                if message[0] == "died":
                    return

        threading.Thread(target=read, daemon=True).start()

    def _handle(self, message) -> None:
        if message[0] == "rollout":
            self.on_rollout(message[1])
            return
        if message[0] == "result":
            _, score, self._metrics, self._episode_stats = message
            if self._result is not None and not self._result.done():
                self._result.set_result(score)
            return
        self.dead = True
        if self._result is not None and not self._result.done():
            self._result.set_exception(RuntimeError("A game's process died"))

    async def play(self, matchup, map_name: str, time_limit: float) -> float | None:
        if self.dead:
            raise RuntimeError("A game's process died")
        self._result = asyncio.get_running_loop().create_future()
        self.conn.send(("game", {"round": self.round, "curriculum": self.curriculum, "matchup": matchup,
                                 "map": map_name, "time_limit": time_limit}))
        return await self._result

    def send_weights(self, vector: np.ndarray) -> None:
        if not self.dead:
            self.conn.send(("weights", vector))

    def stop(self) -> None:
        if not self.dead:
            try:
                self.conn.send(("stop",))
            except OSError:
                pass
        self.process.join(10)
        if self.process.is_alive():
            self.process.terminate()

    # The interface of a CommandAgent that plays in this process.

    def set_round_number(self, round_num: int) -> None:
        self.round = round_num

    def apply_curriculum(self, **settings: Any) -> None:
        self.curriculum = settings
        if settings.get("gamma") is not None:
            self.gamma = settings["gamma"]

    def get_performance_metrics(self) -> dict[str, Any]:
        return self._metrics

    def pop_stats(self) -> dict[str, float]:
        """The game's statistics, with those of the updates since the last game ended."""
        episode, self._episode_stats = self._episode_stats, {}
        return self.learner.pop_stats() | episode


class Collector:
    """Gathers fragments and trains on them in a thread, so games end and start meanwhile."""

    def __init__(self, learner: CommandAgent, agents: list[RemoteAgent]):
        self.learner = learner
        self.agents = agents
        self.fragments: list[dict[str, Any]] = []
        self.task: asyncio.Task[None] | None = None
        self.closing = False
        self.since = time.monotonic()

    def add(self, fragment: dict[str, Any]) -> None:
        self.fragments.append(fragment)
        self._maybe_update()

    def _maybe_update(self) -> None:
        if self.closing or self.task is not None and not self.task.done():
            return
        if sum(len(f["rewards"]) for f in self.fragments) >= self.learner.rollout_size:
            fragments, self.fragments = self.fragments, []
            self.task = asyncio.get_running_loop().create_task(self._update(fragments))
            self.task.add_done_callback(self._updated)

    async def _update(self, fragments: list[dict[str, Any]]) -> None:
        learner = self.learner
        # The stage's settings, which a learner that plays gets at the start of its games.
        current = next((a.curriculum for a in self.agents if a.curriculum), None)
        if current:
            learner.apply_curriculum(**current)
        segments = fill_from_fragments(learner.rollout_buffer, fragments)
        fragments.clear()
        steps, start = len(learner.rollout_buffer), time.monotonic()
        played, self.since = start - self.since, start
        stats = await asyncio.to_thread(learner.ppo_update, 0.0, segments)
        logger.info(f"Played {steps} steps in {played:.0f} s ({steps / played:.0f} a second), "
                    f"trained on them in {time.monotonic() - start:.0f} s; "
                    f"KL before training {stats.get('ppo/kl_at_start', float('nan')):.4f}")
        self.broadcast()

    def _updated(self, task: asyncio.Task[None]) -> None:
        error = None if task.cancelled() else task.exception()
        if error is not None:
            # Fail the games being waited for, which ends the run with this error.
            for a in self.agents:
                if a._result is not None and not a._result.done():
                    a._result.set_exception(error)
            return
        self._maybe_update()

    def broadcast(self) -> None:
        vector = network_vector(self.learner.net)
        for a in self.agents:
            a.send_weights(vector)

    async def close(self) -> None:
        self.closing = True
        if self.task is not None:
            await self.task
        for a in self.agents:
            a.stop()
