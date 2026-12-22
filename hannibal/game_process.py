"""A game's process: StarCraft II and the bots, without torch.

    python -m hannibal.game_process TRAINER_FD NETWORK_FD

hannibal/actors.py starts it and tells it which games to play. The network's decisions come
from the network process (hannibal/network_process.py).

From the trainer:  ("game", job), ("stop",). job["kind"] says how to play it: see play().
To the trainer:    ("rollout", fragment), ("result", result's name or None, report)
"""

from __future__ import annotations

import asyncio
import os
import random
import signal
import sys
from collections import Counter
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any

import numpy as np
from loguru import logger
from sc2.data import AIBuild, Difficulty, Race
from sc2.ids.unit_typeid import UnitTypeId
from sc2.player import Bot, Computer

from hannibal.actions import InvalidCommand
from hannibal.execution import execute
from hannibal.games import allow_concurrent_games, die_with_parent, kill_all_games, play_game
from hannibal.network_process import Reply, Request
from hannibal.observation import Observation
from hannibal.playing import ABILITY_NAMES, Decision, PackedRollout, Player, pack_observation
from hannibal.scaffold import Scaffold
from hannibal.teachers import TEACHERS

RACES = {"random": Race.Random, "terran": Race.Terran, "zerg": Race.Zerg, "protoss": Race.Protoss}
AI_BUILDS = {"random": AIBuild.RandomBuild, "rush": AIBuild.Rush, "timing": AIBuild.Timing, "power": AIBuild.Power,
             "macro": AIBuild.Macro, "air": AIBuild.Air}
# Steps between requests for the game info. python-sc2 asks on every step, but only the
# pathing grid in it changes, and only when buildings or rocks appear or go.
GAME_INFO_EVERY = 8


class RemotePlayer(Player):
    """A Player whose decisions come from the network process. In train_mode it sends its
    rollout to the trainer each time it is full."""

    wants_packed = True

    def __init__(self, network: Connection, *, net: str, seat: int = 0, teachers: list[str] | None = None,
                 d_core: int = 512, greedy: bool = False, name: str = "Hannibal",
                 send_rollout: Callable[[dict[str, Any]], None] | None = None, **settings: Any):
        self.teachers, self.d_core = list(teachers or []), d_core
        super().__init__(train_mode=send_rollout is not None, **settings)
        self.network, self.net, self.seat, self.greedy, self.name = network, net, seat, greedy, name
        self.send_rollout = send_rollout
        self.rollout_buffer: PackedRollout = PackedRollout()
        # The LSTM state after the last step: None before the first, () if only watched.
        self._after: tuple[np.ndarray, np.ndarray] | tuple[()] | None = None

    def _reset_game(self) -> None:
        super()._reset_game()
        self._after = None

    async def on_start(self) -> None:
        ask_game_info_less(self.client)
        await super().on_start()

    def ask(self, packed: dict[str, np.ndarray], decide: bool = True) -> Decision | None:
        """Send the step to the network process; with decide, wait for the orders."""
        first, before = self._after is None, self._after
        self.network.send(Request(self.seat, self.net, first, self.style_index, decide, self.greedy, packed))
        if not decide:
            self._after = ()
            return None
        if self.train_mode:
            self.rollout_buffer.pack()      # while the network thinks
        reply: Reply = self.network.recv()
        self._after = (reply.h, reply.c)
        h, c = before or (None, None)
        return Decision(reply.commands, reply.log_prob, reply.value, h, c)

    def decide(self, observation: Observation, available: np.ndarray, packed: dict[str, np.ndarray] | None) -> Decision:
        assert packed is not None
        decision = self.ask(packed)
        assert decision is not None
        if self._pending_update:
            assert self.send_rollout is not None
            # This step's value bootstraps the rollout, whose last step it follows.
            self.send_rollout(self.rollout_buffer.fragment(decision.value))
            self.rollout_buffer.reset()
            self._pending_update = False
        return decision


def ask_game_info_less(client) -> None:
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


# ----- notes on a game, for comparing models ------------------------------------------


class Notes(Scaffold):
    """Mixed into a bot: the state of the game at full minutes, and when each kind of
    building or upgrade was first there (seconds)."""

    minutes: dict[str, list[int]]
    first: dict[str, int]

    async def on_start(self) -> None:
        self.minutes, self.first = {}, {}
        await super().on_start()

    async def on_step(self, iteration: int) -> None:
        minute = int(self.time // 60)
        if minute and str(minute) not in self.minutes:
            self.minutes[str(minute)] = [
                self.units(UnitTypeId.DRONE).amount, self.townhalls.amount, int(self.supply_army),
                int(self.supply_used), int(self.minerals), int(self.vespene), self.larva.amount,
                sum(g.assigned_harvesters for g in self.gas_buildings.ready)]
        if iteration % 6 == 0:          # about once a second
            for thing in (*(u.name for u in self.structures), *(u.name for u in self.state.upgrades)):
                self.first.setdefault(thing, int(self.time))
        await super().on_step(iteration)


class NotedPlayer(Notes, RemotePlayer):
    pass


class _Successor:
    """In a teacher's student's place: the model that takes over from it. It watches the
    opening too, which keeps its LSTM state up to date."""

    def __init__(self, player: RemotePlayer):
        self.player = player
        self.playing: Callable[[], bool] = lambda: False    # whether it has taken over

    # A recorder's interface, through which a teacher's steps come by.
    def start(self, **_: Any) -> None:
        self.player._reset_game()
        self.player.set_style(self.player.pick_style())

    def add(self, observation, context, encoded, reward) -> None:
        if self.playing():
            return
        # Training needs the LSTM state the model starts from, which comes with an answer.
        self.player.ask(pack_observation(observation, context.availability_bits()), decide=self.player.train_mode)

    def finish(self, *_: Any, **__: Any) -> None:
        return None

    async def act(self, bot, observation, context) -> None:
        if self.player.train_mode:
            await self.player.play_step(bot, observation, context, bot.step_reward)
            return
        decision = self.player.ask(pack_observation(observation, context.availability_bits()))
        assert decision is not None
        for code in decision.commands:
            bot._orders[ABILITY_NAMES[code.ability]] += 1
            try:
                command = context.decode(code)
                context.encode(command)
            except (InvalidCommand, IndexError, ValueError):
                bot.stats["invalid"] += 1
                continue
            await execute(bot, bot.grid, command)


def handover(player: RemotePlayer, teacher: str, minute: float, seed: int):
    """A bot that plays as the teacher until the minute, and as the player from then on."""
    successor = _Successor(player)

    class Handover(Notes, TEACHERS[teacher]):
        async def on_start(self) -> None:
            self._orders, self.student, self.step_reward = Counter(), None, 0.0
            ask_game_info_less(self.client)
            await super().on_start()

        async def on_step(self, iteration: int) -> None:
            if self.student is None and self.time >= minute * 60:
                self.student = successor
            await super().on_step(iteration)

        def _compute_step_reward(self) -> float:
            self.step_reward = super()._compute_step_reward()
            return self.step_reward

        async def on_end(self, game_result) -> None:
            await super().on_end(game_result)
            if player.train_mode:
                player.finish(self, game_result)

        async def decide_style(self, plan) -> None:
            if self.student is None:
                await super().decide_style(plan)

    bot = Handover(recorder=successor, seed=seed, strict=False)
    successor.playing = lambda: bot.student is not None
    return bot


# ----- opponents -----------------------------------------------------------------------


def make_opponent(matchup, network: Connection | None = None, snapshots: str = "", settings: dict[str, Any] | None = None):
    """The player for a curriculum.Matchup. Self-play needs the network's line, the folder
    of the snapshots and the settings of a RemotePlayer."""
    spec = matchup.spec
    if spec.kind == "passive":
        from opponents.terran.noop_bot import NoopBot
        return Bot(RACES[matchup.race], NoopBot(), name="Passive")
    if spec.kind == "builtin":
        assert spec.difficulty is not None
        return Computer(RACES[spec.race], Difficulty[spec.difficulty], AI_BUILDS[spec.build])
    if spec.kind == "scripted":
        from opponents import SCRIPTED_BOTS
        assert matchup.bot is not None
        race, bot_class = SCRIPTED_BOTS[matchup.bot]
        return Bot(race, bot_class(), name=matchup.bot)
    if spec.kind == "teacher":
        assert matchup.bot is not None
        teacher = TEACHERS[matchup.bot](seed=random.randrange(2**31), strict=False)
        return Bot(Race.Zerg, teacher, name=matchup.name)
    assert matchup.checkpoint is not None and network is not None
    scipio = RemotePlayer(network, net=os.path.join(snapshots, matchup.checkpoint), seat=1, name="Scipio",
                          seed=random.randrange(2**31), **(settings or {}))
    return Bot(Race.Zerg, scipio, name="Scipio")


# ----- the process -----------------------------------------------------------------------


def play(job: dict[str, Any], agent: RemotePlayer | None, network: Connection) -> tuple[str | None, dict[str, Any]]:
    """Play one game. Returns the result's name (None if the game crashed) and a report.

    kind "train": the agent, which records, against job["matchup"]. With job["handover"] =
                  (teacher, minute), a teacher plays until then, and only the rest is recorded.
    kind "match": the network job["net"] against the built-in AI, with notes. With
                  job["handover"] = (teacher, minute), the teacher plays until then."""
    if job["kind"] == "train":
        assert agent is not None
        agent.set_round_number(job["round"])
        agent.apply_curriculum(**job["curriculum"])
        bot: Any = agent
        if job.get("handover"):
            teacher, minute = job["handover"]
            bot = handover(agent, teacher, minute, random.randrange(2**31))
        foe = make_opponent(job["matchup"], network, job["snapshots"],
                            dict(teachers=agent.teachers, d_core=agent.d_core,
                                 free_style_fraction=agent.free_style_fraction))
    else:
        player = NotedPlayer(network, net=job["net"], seed=job["seed"], free_style_fraction=1.0, name=job["arm"])
        if job.get("style"):
            player.pick_style = lambda: job["style"]
        if job.get("handover"):
            teacher, minute = job["handover"]
            bot = handover(player, teacher, minute, job["seed"])
        else:
            bot = player
        foe = Computer(Race[job["race"]], Difficulty[job["difficulty"]], AIBuild[job["build"]])
    try:
        result = asyncio.run(play_game(job["map"], [Bot(Race.Zerg, bot, name=getattr(bot, "name", "Hannibal")), foe],
                                       job["time_limit"]))
    except Exception:
        logger.exception("The game failed; it is not counted")
        result = None
    if job["kind"] == "train":
        assert agent is not None
        if result is None:
            # The crashed game's steps must not be joined to the next game's.
            agent.rollout_buffer.drop_unfinished()
            agent._pending_update = False
            agent.pop_stats()
            return None, {}
        return result.name, {"metrics": bot.get_performance_metrics(), "stats": agent.pop_stats(),
                             "model_steps": agent._steps}
    return result.name if result else None, {
        "length": round(getattr(bot, "time", 0.0) / 60, 1) if result else 0.0, "minutes": getattr(bot, "minutes", {}),
        "first": getattr(bot, "first", {}), "orders": dict(getattr(bot, "_orders", {}))}


def main() -> None:
    die_with_parent()
    signal.signal(signal.SIGINT, signal.SIG_IGN)            # Ctrl+C is the trainer's to handle

    def quit_now(*_: Any) -> None:
        kill_all_games()
        os._exit(1)

    signal.signal(signal.SIGTERM, quit_now)
    allow_concurrent_games()
    trainer, network = (Connection(int(fd)) for fd in sys.argv[1:])
    agent = None
    try:
        while (message := trainer.recv())[0] != "stop":
            if message[0] == "agent":           # the settings of the agent that trains
                agent = RemotePlayer(network, send_rollout=lambda f: trainer.send(("rollout", f)), **message[1])
                continue
            trainer.send(("result", *play(message[1], agent, network)))
    except (EOFError, OSError):
        quit_now()                              # the trainer is gone
    kill_all_games()


if __name__ == "__main__":
    main()
