"""Student: plays with the arch5 command network (hannibal/command_net.py).

The same loop as a Teacher (hannibal/teachers/base.py), with the network in place of
decide(): observe, run the encoders and the LSTM, sample up to K commands, check each
against the step, carry it out. Commands the step doesn't allow are skipped and counted.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from sc2.data import Result

from hannibal.actions import EncodedCommand, InvalidCommand, MapGrid, StepContext, generic_index_map
from hannibal.command_net import CommandNet, NetConfig, sample_step
from hannibal.execution import execute
from hannibal.observation import observe
from hannibal.scaffold import Scaffold
from hannibal.teachers.base import GAME_STEP


def load_net(checkpoint: Path | str, device: torch.device) -> tuple[CommandNet, list[str]]:
    ck = torch.load(checkpoint, map_location=device)
    net = CommandNet(NetConfig(**ck["net_cfg"])).to(device)
    net.load_state_dict(ck["net"])
    net.eval()
    return net, list(ck.get("teachers", []))


class Student(Scaffold):
    def __init__(self, net: CommandNet, style: int = 0, greedy: bool = False, seed: int = 0,
                 **scaffold_kwargs: Any):
        """style: 0 for none, or 1 + the index of a teacher in the checkpoint's list."""
        super().__init__(**scaffold_kwargs)
        self.net = net
        self.device = next(net.parameters()).device
        self.style = torch.tensor([style], device=self.device)
        self.greedy = greedy
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.rng = random.Random(seed)
        self.stats: Counter[str] = Counter()
        self.grid: MapGrid | None = None
        self.context: StepContext | None = None
        self._index_map: dict[int, int] = {}
        self._state: tuple[torch.Tensor, torch.Tensor] | None = None

    async def on_start(self) -> None:
        self.client.game_step = GAME_STEP
        self.grid = MapGrid.from_game_info(self.game_info)
        self._index_map = generic_index_map(self.game_data)
        self.reset_cumulative_stats()
        self.stats.clear()
        self._state = None

    async def on_step(self, iteration: int) -> None:
        assert self.grid is not None
        observation, context = await observe(self, self.grid, self._index_map)
        self.context = context
        self._compute_step_reward()      # keeps the bookkeeping the observation reads, as for a teacher
        await self.act(self, observation, context)

    async def act(self, bot, observation, context) -> None:
        """Run the student on the game owner's observation, including under DAgger."""
        assert bot.grid is not None
        dev = self.device

        def tensor(a) -> torch.Tensor:
            return torch.from_numpy(a).to(dev).float().unsqueeze(0).unsqueeze(0)

        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            enc, self._state = self.net.encode(tensor(observation.spatial), tensor(observation.scalars),
                                               tensor(observation.entities), self.style, self._state)
            available = torch.from_numpy(context.availability_bits()).to(dev)
            sampled = sample_step(self.net, enc, available, greedy=self.greedy, generator=self.generator)

        for s in sampled:
            encoded = EncodedCommand(s.ability, s.units, s.target_kind, s.target_token, s.cell, s.sub, s.queued)
            try:
                command = context.decode(encoded)
                context.encode(command)          # the same checks a teacher's commands get
            except (InvalidCommand, IndexError, ValueError):
                self.stats["invalid"] += 1
                continue
            if await execute(bot, bot.grid, command):
                self.stats["executed"] += 1
            else:
                self.stats["not_executed"] += 1
        self.stats["steps"] += 1
        self.stats["commands"] += len(sampled)

    async def on_end(self, game_result: Result) -> None:
        logger.info(f"Student game over: {game_result.name} at {self.time / 60:.1f} min, {dict(self.stats)}")
