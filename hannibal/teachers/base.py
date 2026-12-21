"""Teacher: the base class of the scripted bots Hannibal learns to imitate.

A teacher reads the game through the normal python-sc2 fields and returns Commands from
decide(); it never orders units itself. Every step the base class builds the arch5
observation, checks the teacher's commands against it (hannibal/actions.py), carries
them out (hannibal/execution.py) and, with a recorder, records the step for imitation.

Rules for teacher authors:
  1. Orders only through decide(). unit.attack(), self.train(), self.do() and the rest
     raise DirectOrderError: the student could never see those orders.
  2. At most MAX_COMMANDS commands a step, most important first. Extra ones are
     dropped and counted. Give units with the same order one command.
  3. Decide from the game state. Remember anything you observed, but check facts about
     your own play ("do I have a pool?") against the game, not against what you
     ordered: during DAgger the student plays and your orders aren't carried out.
  4. Randomness only from self.rng, which is seeded per game.
  5. Points are rounded to the grid; buildings snap to the nearest valid spot.

    class MyTeacher(Teacher):
        name = "my_teacher"

        def decide(self) -> list[Command]:
            larva = [l.tag for l in self.larva if self.can(AbilityId.LARVATRAIN_DRONE, l)]
            return [Command(AbilityId.LARVATRAIN_DRONE, units=tuple(larva[:1]))] if larva else []
"""

from __future__ import annotations

import inspect
import random
from collections import Counter
from collections.abc import Awaitable
from typing import Any, ClassVar

from loguru import logger
from s2clientprotocol import sc2api_pb2 as sc_pb
from sc2.action import combine_actions
from sc2.data import ActionResult, Result
from sc2.protocol import ProtocolError
from sc2.ids.ability_id import AbilityId
from sc2.unit import Unit

from hannibal.actions import (
    MAX_COMMANDS,
    Command,
    EncodedCommand,
    InvalidCommand,
    MapGrid,
    StepContext,
    generic_index_map,
)
from hannibal.demos import DemoRecorder
from hannibal.execution import execute
from hannibal.observation import observe
from hannibal.scaffold import Scaffold

GAME_STEP = 4


def _ability_name(ability_id: object) -> str:
    try:
        return AbilityId(int(ability_id)).name  # pyright: ignore[reportArgumentType]
    except (ValueError, TypeError):
        return str(ability_id)


def _result_name(result: object) -> str:
    try:
        return ActionResult(int(result)).name  # pyright: ignore[reportArgumentType]
    except (ValueError, TypeError):
        return str(result)


class DirectOrderError(RuntimeError):
    """A teacher ordered units without going through decide()."""


class Teacher(Scaffold):
    name: ClassVar[str] = ""

    def __init__(self, recorder: DemoRecorder | None = None, seed: int = 0, strict: bool = True,
                 **scaffold_kwargs: Any):
        """strict: raise on an invalid command (for writing and testing teachers);
        otherwise skip it and count it in self.stats."""
        super().__init__(**scaffold_kwargs)
        # With False, python-sc2 sends unit.attack() and the like through self.do(),
        # which raises below; with True they would silently do nothing.
        self.unit_command_uses_self_do = False
        self.recorder = recorder
        self.student = None  # Optional DAgger actor. The teacher supplies labels only.
        self.seed = seed
        self.rng = random.Random(seed)
        self.strict = strict
        self.stats: Counter[str] = Counter()
        self.grid: MapGrid | None = None
        self.context: StepContext | None = None
        self._index_map: dict[int, int] = {}

    # ----- what teachers write ------------------------------------------------

    def decide(self) -> list[Command] | Awaitable[list[Command]]:
        """Called once per step. Return at most MAX_COMMANDS commands, most important
        first. May be a coroutine (async def) if it needs queries."""
        raise NotImplementedError

    def rebuild_state(self) -> None:
        """Rebuild any remembered plan from the game. Called when the teacher starts
        advising mid-game; the default does nothing."""

    # ----- helpers for teachers -----------------------------------------------

    def can(self, ability: AbilityId, unit: Unit | int) -> bool:
        """Whether the unit can use the ability now and is selectable this step: the
        same check the student's mask makes."""
        tag = unit.tag if isinstance(unit, Unit) else int(unit)
        return self.context is not None and self.context.can(ability, tag)

    @property
    def tokens(self) -> frozenset[int]:
        """Tags of the own units and structures selectable this step."""
        if self.context is None:
            return frozenset()
        return frozenset(self.context.own_slot)

    def able(self, ability: AbilityId, units) -> list[int]:
        """Tags of the given units that can use the ability now."""
        return [u.tag for u in units if self.can(ability, u)]

    # ----- the game loop --------------------------------------------------------

    def do(self, *args: Any, **kwargs: Any) -> bool:  # pyright: ignore[reportIncompatibleMethodOverride]
        raise DirectOrderError(
            f"{type(self).__name__} ordered units directly. Teachers return Commands from decide(); "
            "orders issued any other way are invisible to the student."
        )

    async def on_start(self) -> None:
        self.client.game_step = GAME_STEP
        self.grid = MapGrid.from_game_info(self.game_info)
        self._index_map = generic_index_map(self.game_data)
        self.reset_cumulative_stats()
        self.rng = random.Random(self.seed)
        self.stats.clear()
        if self.recorder is not None:
            self.recorder.start(map=self.game_info.map_name, seed=self.seed,
                                enemy_race=self.enemy_race.name)

    async def on_step(self, iteration: int) -> None:
        assert self.grid is not None
        # Orders the game refused since the last step, by ability and reason (saved with
        # the recording; a refused order looks executed from here).
        observation, context = await observe(self, self.grid, self._index_map)
        self.context = context
        reward = self._compute_step_reward()

        commands = self.decide()
        if inspect.isawaitable(commands):
            commands = await commands
        commands = list(commands or [])
        if len(commands) > MAX_COMMANDS:
            self.stats["dropped"] += len(commands) - MAX_COMMANDS
            commands = commands[:MAX_COMMANDS]

        encoded: list[EncodedCommand] = []
        for command in commands:
            try:
                encoded.append(context.encode(command))
            except InvalidCommand:
                if self.strict:
                    raise
                self.stats["invalid"] += 1
                continue
            if self.student is not None:
                continue
            if await execute(self, self.grid, command):
                self.stats["executed"] += 1
            else:
                self.stats["not_executed"] += 1

        if self.student is not None:
            await self.student.act(self, observation, context)
        if self.recorder is not None:
            self.recorder.add(observation, context, encoded, reward)
        self.stats["steps"] += 1
        await self._send_orders()

    async def _send_orders(self) -> None:
        """Send this step's orders now, as python-sc2 would after on_step, but keep the
        game's answer: an order it refuses (no money, can't place there) would
        otherwise look executed. Refusals are counted in the stats by ability and reason."""
        client = getattr(self, "client", None)
        if not self.actions or client is None:
            return
        combined = list(combine_actions(self.actions))
        self.actions.clear()
        try:
            response = await client._execute(action=sc_pb.RequestAction(  # pyright: ignore[reportAttributeAccessIssue]
                actions=(sc_pb.Action(action_raw=a) for a in combined)))  # pyright: ignore[reportAttributeAccessIssue]
        except ProtocolError:
            return
        for raw, result in zip(combined, response.action.result):
            if result != ActionResult.Success.value:
                self.stats[f"refused {_ability_name(raw.unit_command.ability_id)}: {_result_name(result)}"] += 1

    async def on_end(self, game_result: Result) -> None:
        if self.recorder is not None:
            # enemy_race was set at the start; a Random opponent's race is known once seen.
            path = self.recorder.finish(game_result.name, game_time=self.time, stats=dict(self.stats),
                                        final_potential=self.final_potential(),
                                        enemy_race_seen=self.enemy_race.name)
            if path is not None:
                logger.info(f"Recorded {self.name} game: {path}")
