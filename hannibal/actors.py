"""Play games in processes of their own while this process trains (arch5).

    this process (the learner) --weights--> network process <--steps, orders--> game processes
              ^------------------- fragments of play and results --------------------'

Games in one process take turns on one CPU core, and all wait while the network trains. Here
each game has a process without torch (hannibal/game_process.py), and one process runs the
network for all of them (hannibal/network_process.py). A game sends its play in fragments of
FRAGMENT_STEPS steps, compressed. The learner updates on fragments of all games together and
sends the new weights to the network process, which takes them over between two steps. Each step
keeps the probability it was played with, so steps from slightly older weights are still
scored correctly.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any

from loguru import logger

from hannibal.memory import PUSH_AFTER_SECONDS, PUSH_MB, push_unused
from hannibal.network_process import network_vector
from hannibal.playing import PackedRollout
from hannibal.processes import GameProcesses
from hannibal.rl5 import CommandAgent

FRAGMENT_STEPS = 512
SCORES = {"Victory": 1.0, "Defeat": 0.0}        # anything else is a tie or a timeout: 0.5


class RemoteAgent:
    """What train.py uses of a slot's agent, for a game in another process."""

    def __init__(self, learner: CommandAgent, line: Connection, on_rollout: Callable[[dict[str, Any]], None],
                 snapshots: str = "", seed: int = 0):
        self.learner = learner
        self.line = line
        self.on_rollout = on_rollout
        self.snapshots = snapshots
        self.rollout_buffer = PackedRollout()               # always empty: the process has the steps
        self.gamma = learner.gamma
        self.round = 0
        self.curriculum: dict[str, Any] = {}
        self._metrics: Any = None
        self._episode_stats: dict[str, float] = {}
        self.model_steps = 0            # of the last game, by the model and not a teacher
        self._result: asyncio.Future[str | None] | None = None
        self.dead = False
        line.send(("agent", dict(net="learner", teachers=learner.teachers, d_core=learner.d_core,
                                 free_style_fraction=learner.free_style_fraction, rollout_size=FRAGMENT_STEPS,
                                 name=learner.name, seed=seed)))

    def start_reading(self) -> None:
        """Call inside the event loop."""
        loop = asyncio.get_running_loop()

        def read() -> None:
            while True:
                try:
                    message = self.line.recv()
                except (EOFError, OSError):
                    message = ("died",)
                try:
                    loop.call_soon_threadsafe(self._handle, message)
                except RuntimeError:                        # the loop has closed
                    return
                if message[0] == "died":
                    return

        threading.Thread(target=read, daemon=True).start()

    def _handle(self, message: tuple[Any, ...]) -> None:
        if message[0] == "rollout":
            self.on_rollout(message[1])
            return
        if message[0] == "result":
            _, name, report = message
            self._metrics, self._episode_stats = report.get("metrics"), report.get("stats", {})
            self.model_steps = report.get("model_steps", 0)
            if self._result is not None and not self._result.done():
                self._result.set_result(name)
            return
        self.dead = True
        self.fail(RuntimeError("A game's process died"))

    def fail(self, error: BaseException) -> None:
        """End the game being waited for with an error."""
        if self._result is not None and not self._result.done():
            self._result.set_exception(error)

    async def play(self, matchup, map_name: str, time_limit: float,
                   handover: tuple[str, float] | None = None) -> float | None:
        """Hannibal's score: 1 win, 0.5 tie or timeout, 0 loss; None if the game crashed.
        handover: a teacher that plays until that minute."""
        if self.dead:
            raise RuntimeError("A game's process died")
        self._result = asyncio.get_running_loop().create_future()
        self.line.send(("game", {"kind": "train", "round": self.round, "curriculum": self.curriculum,
                                 "matchup": matchup, "map": map_name, "time_limit": time_limit,
                                 "snapshots": self.snapshots, "handover": handover}))
        tidy = asyncio.create_task(_tidy_later())
        try:
            name = await self._result
        finally:
            tidy.cancel()
        return None if name is None else SCORES.get(name, 0.5)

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


async def _tidy_later() -> None:
    await asyncio.sleep(PUSH_AFTER_SECONDS)
    await asyncio.to_thread(push_unused, PUSH_MB)


class Collector:
    """Gathers fragments and trains on them in a thread, so games end and start meanwhile."""

    def __init__(self, learner: CommandAgent, control: Connection):
        self.learner = learner
        self.control = control                  # the line to the network process
        self.agents: list[RemoteAgent] = []
        self.fragments: list[dict[str, Any]] = []
        self.task: asyncio.Task[None] | None = None
        self.closing = False
        self.since = time.monotonic()
        control.send(("net", "learner", dict(learner.net_cfg.__dict__), network_vector(learner.net)))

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
        learner.rollout_buffer = buffer = PackedRollout()
        segments = [buffer.extend(f) for f in fragments]
        fragments.clear()
        steps, start = len(buffer), time.monotonic()
        played, self.since = start - self.since, start
        stats = await asyncio.to_thread(learner.ppo_update, 0.0, segments)
        logger.info(f"Played {steps} steps in {played:.0f} s ({steps / played:.0f} a second), "
                    f"trained on them in {time.monotonic() - start:.0f} s; "
                    f"KL before training {stats.get('ppo/kl_at_start', float('nan')):.4f}")
        self.control.send(("weights", "learner", network_vector(learner.net)))

    def _updated(self, task: asyncio.Task[None]) -> None:
        error = None if task.cancelled() else task.exception()
        if error is not None:
            for a in self.agents:               # which ends the run with this error
                a.fail(error)
            return
        self._maybe_update()

    async def close(self) -> None:
        self.closing = True
        if self.task is not None:
            await self.task


class RemoteGames:
    """The games of train.py's slots, each in a process of its own."""

    def __init__(self, learner: CommandAgent, games: int, snapshots: str = ""):
        self.processes = GameProcesses(games)
        self.collector = Collector(learner, self.processes.control)
        self.agents = [RemoteAgent(learner, line, self.collector.add, snapshots, seed=learner.rng.randrange(2**31))
                       for line in self.processes.lines]
        self.collector.agents = self.agents

    def start(self) -> None:
        """Call inside the event loop."""
        for agent in self.agents:
            agent.start_reading()

    async def close(self) -> None:
        await self.collector.close()
        self.processes.close()
