"""The game's side of an arch5 agent: observe, give the orders the network chose, add up the
reward, and keep what was played for training.

Player leaves the decisions to a subclass. rl5.CommandAgent runs the network itself. A game in
a process of its own (hannibal/game_process.py) asks the shared network process. This module
doesn't import torch, so that such a process doesn't either: with its GPU libraries torch takes
about 0.9 GB in every process that uses it.
"""

from __future__ import annotations

import random
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
from loguru import logger
from sc2.data import Result

from hannibal.actions import (
    ABILITIES,
    EncodedCommand,
    InvalidCommand,
    MapGrid,
    StepContext,
    generic_index_map,
    pack_commands,
)
from hannibal.execution import execute
from hannibal.observation import N_OWN_TOKENS, Observation, observe
from hannibal.scaffold import Scaffold
from hannibal.teachers.base import GAME_STEP

# Ability names for a stage's locked_actions: the AbilityId names of the command table.
ACTION_NAMES: dict[str, int] = {spec.ability.name: i for i, spec in enumerate(ABILITIES) if spec.ability}
ABILITY_NAMES = [spec.ability.name if spec.ability else "END_STEP" for spec in ABILITIES]

# The result's reward, as in arch4: added to the last step, never scaled.
WIN_REWARD = 10.0
LOSS_REWARD = -10.0
TIE_REWARD = -8.0


# ----- what was played ---------------------------------------------------------------


def pack_observation(observation: Observation, available: np.ndarray) -> dict[str, np.ndarray]:
    """What the network reads of a step, as it is stored. available: (N_OWN, N_ABILITIES) bool."""
    return {
        "spatial": np.round(np.clip(observation.spatial, 0.0, 1.0) * 255).astype(np.uint8),
        "scalars": observation.scalars.astype(np.float16),
        "entities": observation.entities.astype(np.float16),
        "available": np.packbits(available, axis=-1),
    }


class Rollout:
    """The steps played since the last PPO update, on the CPU. A finished game stays and the
    next game's steps follow it; dones mark where games end."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.steps: list[dict[str, np.ndarray]] = []
        self.rewards: list[float] = []
        self.dones: list[float] = []
        self.values: list[float] = []

    def __len__(self) -> int:
        return len(self.rewards)

    def add(self, step: dict[str, np.ndarray], value: float) -> None:
        self.steps.append(step)
        self.rewards.append(0.0)       # settled by the next observation, or by on_end
        self.dones.append(0.0)
        self.values.append(value)

    def drop_unfinished(self) -> None:
        """Drop the steps after the last finished game (a game that crashed), so they are
        never joined to the next game's."""
        done_at = [i for i, d in enumerate(self.dones) if d > 0.5]
        self._keep(done_at[-1] + 1 if done_at else 0)

    def _keep(self, n: int) -> None:
        for values in (self.steps, self.rewards, self.dones, self.values):
            del values[n:]

    def window(self, start: int, stop: int) -> dict[str, np.ndarray]:
        """Steps start to stop, an array per key."""
        steps = self.steps[start:stop]
        return {key: np.stack([s[key] for s in steps]) for key in steps[0]}

    def log_probs(self) -> np.ndarray:
        return np.array([float(s["log_prob"]) for s in self.steps], dtype=np.float32)


class PackedRollout(Rollout):
    """A Rollout that compresses its steps in blocks: 55 KB a step become about 2 KB, because
    most of a step is a map that hardly changes. steps holds only the newest, not packed yet."""

    BLOCK = 32

    def reset(self) -> None:
        super().reset()
        self.blocks: list[tuple[int, Any, bytes]] = []     # (steps, layout, compressed)
        self.starts: list[int] = []                        # each block's first step
        self.packed = 0                                    # steps in blocks
        self._log_probs: list[float] = []
        self._open: dict[int, dict[str, np.ndarray]] = {}  # the blocks unpacked last

    def add(self, step: dict[str, np.ndarray], value: float) -> None:
        super().add(step, value)
        self._log_probs.append(float(step["log_prob"]))

    def pack(self, everything: bool = False) -> None:
        """Compress the full blocks, or everything. About 3 ms a block."""
        while len(self.steps) >= (1 if everything else self.BLOCK):
            n = min(self.BLOCK, len(self.steps))
            arrays = {key: np.stack([s[key] for s in self.steps[:n]]) for key in self.steps[0]}
            layout = tuple((key, a.dtype.str, a.shape[1:]) for key, a in arrays.items())
            self._append(n, layout, _compress(b"".join(a.tobytes() for a in arrays.values())))
            del self.steps[:n]

    def _append(self, n: int, layout: Any, data: bytes) -> None:
        self.blocks.append((n, layout, data))
        self.starts.append(self.packed)
        self.packed += n

    def fragment(self, bootstrap: float) -> dict[str, Any]:
        """Everything here, to send to the trainer. bootstrap is the value after the last step."""
        self.pack(everything=True)
        return {"blocks": self.blocks, "rewards": self.rewards, "dones": self.dones, "values": self.values,
                "log_probs": self._log_probs, "bootstrap": float(bootstrap)}

    def extend(self, fragment: dict[str, Any]) -> tuple[int, float]:
        """Add a fragment after the steps here. Returns its length and bootstrap value: a
        segment, as ppo_update takes them."""
        if self.steps:
            raise ValueError("Only packed steps can be followed by a fragment")
        for n, layout, data in fragment["blocks"]:
            self._append(n, layout, data)
        for name in ("rewards", "dones", "values"):
            getattr(self, name).extend(fragment[name])
        self._log_probs.extend(fragment["log_probs"])
        return len(fragment["rewards"]), fragment["bootstrap"]

    def _keep(self, n: int) -> None:
        if n < self.packed:
            first = bisect_right(self.starts, n) - 1       # the block that n falls in
            start = self.starts[first]
            rest = self.window(start, n) if n > start else {}
            del self.blocks[first:], self.starts[first:]
            self.packed = start
            self._open.clear()
            self.steps = [{key: a[i] for key, a in rest.items()} for i in range(n - start)]
        else:
            del self.steps[n - self.packed:]
        for values in (self.rewards, self.dones, self.values, self._log_probs):
            del values[n:]

    def window(self, start: int, stop: int) -> dict[str, np.ndarray]:
        parts = []
        at = start
        while at < min(stop, self.packed):
            b = bisect_right(self.starts, at) - 1
            first, block = self.starts[b], self._unpack(b)
            end = min(stop, first + self.blocks[b][0])
            parts.append({key: a[at - first:end - first] for key, a in block.items()})
            at = end
        if at < stop:
            loose = self.steps[at - self.packed:stop - self.packed]
            parts.append({key: np.stack([s[key] for s in loose]) for key in loose[0]})
        if len(parts) == 1:
            return parts[0]
        return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}

    def _unpack(self, b: int) -> dict[str, np.ndarray]:
        if b not in self._open:
            n, layout, data = self.blocks[b]
            raw, at, block = _decompress(data), 0, {}
            for key, dtype, shape in layout:
                size = n * int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
                block[key] = np.frombuffer(raw, dtype=dtype, count=size // np.dtype(dtype).itemsize,
                                           offset=at).reshape(n, *shape)
                at += size
            if len(self._open) >= 2:                       # neighbouring windows share a block
                self._open.pop(next(iter(self._open)))
            self._open[b] = block
        return self._open[b]

    def log_probs(self) -> np.ndarray:
        return np.array(self._log_probs, dtype=np.float32)


def _codec() -> tuple[Any, Any]:
    try:
        from compression import zstd            # Python 3.14
    except ImportError:
        import zlib
        return zlib.compress, zlib.decompress
    return zstd.compress, zstd.decompress


def _compress(data: bytes) -> bytes:
    return _codec()[0](data, 1)


def _decompress(data: bytes) -> bytes:
    return _codec()[1](data)


# ----- playing -----------------------------------------------------------------------


@dataclass
class Decision:
    """What the network chose for a step."""
    commands: list[EncodedCommand]
    log_prob: float             # of all of them, with the END_STEP that closed the step
    value: float
    h: np.ndarray | None = None     # the LSTM state the step started from, for training
    c: np.ndarray | None = None


class Player(Scaffold):
    """Plays with decide()'s orders and, in train_mode, records what it played."""

    name = "Hannibal"
    teachers: list[str]
    d_core: int

    def __init__(self, *, train_mode: bool, seed: int, free_style_fraction: float = 0.5, rollout_size: int = 1024,
                 gamma: float = 0.999, **scaffold_kwargs: Any):
        super().__init__(**scaffold_kwargs)
        if not 0.0 <= free_style_fraction <= 1.0:
            raise ValueError("free_style_fraction must be in [0, 1]")
        self.train_mode = bool(train_mode)
        self.rng = random.Random(seed)
        self.free_style_fraction = free_style_fraction
        self.rollout_size = rollout_size
        self.gamma = gamma
        self._gamma_base = gamma
        self.ent_coef = 0.001
        self.shaping_scale = 1.0
        self._locked = np.zeros(0, dtype=np.int64)
        self.round_number = 0
        self.rollout_buffer = Rollout()
        self._episode_stats: dict[str, float] = {}
        self._pending_update = False
        self.grid: MapGrid | None = None
        self.context: StepContext | None = None
        self._index_map: dict[int, int] = {}
        self._reset_game()

    # ----- what a subclass provides ----------------------------------------------

    def decide(self, observation: Observation, available: np.ndarray, packed: dict[str, np.ndarray] | None) -> Decision:
        """The network's orders for this step. packed is pack_observation's, if train_mode or
        wants_packed. If _pending_update is set, the rollout is full: hand it on first, with
        this step's value as its bootstrap."""
        raise NotImplementedError

    wants_packed = False

    def set_style(self, style: int) -> None:
        self.style_index = style

    # ----- settings ----------------------------------------------------------------

    def set_round_number(self, round_num: int) -> None:
        self.round_number = round_num

    def apply_curriculum(self, *, shaping_scale: float, ent_coef: float, locked_actions=(),
                         gamma: float | None = None) -> None:
        unknown = sorted(set(locked_actions) - set(ACTION_NAMES))
        if unknown:
            raise ValueError(f"Unknown ability names in locked_actions: {unknown}")
        self.shaping_scale = float(shaping_scale)
        self.ent_coef = float(ent_coef)
        self.gamma = float(gamma) if gamma is not None else self._gamma_base
        self._locked = np.array(sorted(ACTION_NAMES[n] for n in set(locked_actions)), dtype=np.int64)

    def pick_style(self) -> int:
        """A game's style: 0 ("no teacher") in free_style_fraction of the games, so RL
        improves one policy of its own and not only the teachers' niches; a random
        teacher's otherwise."""
        if not self.teachers or self.rng.random() < self.free_style_fraction:
            return 0
        return self.rng.randint(1, len(self.teachers))

    def pop_stats(self) -> dict[str, float]:
        stats, self._episode_stats = self._episode_stats, {}
        return stats

    # ----- a game --------------------------------------------------------------------

    def _reset_game(self) -> None:
        self._last_step = False
        self._reward_sum = 0.0
        self._steps = 0
        self.stats: Counter[str] = Counter()
        self._orders: Counter[str] = Counter()

    async def on_start(self) -> None:
        self.client.game_step = GAME_STEP
        self.grid = MapGrid.from_game_info(self.game_info)
        self._index_map = generic_index_map(self.game_data)
        self.reset_cumulative_stats()
        self._reset_game()
        self.set_style(self.pick_style())
        # The buffer carries over from the last game; if it filled then, update now.
        self._pending_update = self.train_mode and len(self.rollout_buffer) >= self.rollout_size

    async def on_step(self, iteration: int) -> None:
        assert self.grid is not None
        observation, context = await observe(self, self.grid, self._index_map)
        self.context = context
        await self.play_step(self, observation, context, self._compute_step_reward())

    async def play_step(self, bot: Scaffold, observation: Observation, context: StepContext, reward: float) -> None:
        """Play a step of bot's game: this player's own, or a teacher's that handed over to it.
        reward is the shaped reward since the last step."""
        reward *= self.shaping_scale
        if self._last_step:
            self._reward_sum += reward
            if self.train_mode and len(self.rollout_buffer):
                self.rollout_buffer.rewards[-1] += reward

        available = context.availability_bits()
        if self._locked.size:
            available[:, self._locked] = False
        packed = pack_observation(observation, available) if self.train_mode or self.wants_packed else None
        decision = self.decide(observation, available, packed)

        for code in decision.commands:
            self._orders[ABILITY_NAMES[code.ability]] += 1
            try:
                command = context.decode(code)
                context.encode(command)
            except (InvalidCommand, IndexError, ValueError):
                self.stats["invalid"] += 1
                continue
            if await execute(bot, context.grid, command):
                self.stats["executed"] += 1
            else:
                self.stats["not_executed"] += 1
        self.stats["commands"] += len(decision.commands)
        self._steps += 1
        self._last_step = True

        if self.train_mode:
            assert packed is not None
            orders = pack_commands(decision.commands, N_OWN_TOKENS)
            orders["units"] = np.packbits(orders["units"], axis=-1)
            nothing = np.zeros(self.d_core, dtype=np.float16)
            self.rollout_buffer.add({
                **packed, **orders,
                "log_prob": np.array(decision.log_prob, dtype=np.float32),
                "style": np.array(self.style_index, dtype=np.int64),
                "h": nothing if decision.h is None else decision.h,
                "c": nothing if decision.c is None else decision.c,
            }, decision.value)
            if len(self.rollout_buffer) >= self.rollout_size:
                self._pending_update = True

    async def on_end(self, game_result: Result) -> None:
        self.finish(self, game_result)

    def finish(self, bot: Scaffold, game_result: Result) -> None:
        """The end of bot's game."""
        final = {Result.Victory: WIN_REWARD, Result.Defeat: LOSS_REWARD}.get(game_result, TIE_REWARD)
        if self.train_mode and self._last_step and len(self.rollout_buffer):
            self.rollout_buffer.rewards[-1] += final
            self.rollout_buffer.dones[-1] = 1.0
        metrics = bot._prev_metrics or {}
        steps = max(1, self._steps)
        commands = self.stats["commands"]
        self._episode_stats = {
            "env/final_reward": float(final),
            "env/final_potential": bot.final_potential(),
            "env/trade_balance": metrics.get("value_killed", 0.0) - metrics.get("value_lost", 0.0),
            "env/friendly_fire": metrics.get("friendly_fire", 0.0),
            "env/episode_avg_reward": (self._reward_sum + final) / steps,
            "env/result": float(game_result == Result.Victory),
            "env/episode_length": float(steps),
            "env/style": float(self.style_index),
            "env/commands_per_step": commands / steps,
            "env/invalid_rate": self.stats["invalid"] / max(1, commands),
            "env/not_executed_rate": self.stats["not_executed"] / max(1, commands),
        }
        logger.info(f"{self.name} game over: {game_result.name} at {bot.time / 60:.1f} min, "
                    f"style {self.style_index}, {dict(self.stats)}, "
                    f"friendly fire {metrics.get('friendly_fire', 0.0):.0f}, orders {dict(self._orders.most_common(12))}")
