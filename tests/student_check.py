"""Live check of the arch5 student: one short game with an untrained (or given) network
against VeryEasy. It checks the loop runs end to end (observe, encode, sample, check,
execute) and reports the step time and how many sampled commands the game refused.

Run with: SC2PATH=$PWD/StarCraftII python3 tests/student_check.py
"""

import asyncio
import os
import time
from pathlib import Path

import torch
from sc2.data import Difficulty, Race
from sc2.player import Bot, Computer

from hannibal.command_net import CommandNet, NetConfig
from hannibal.games import kill_all_games, play_game
from hannibal.student import Student, load_net

CHECKPOINT = os.environ.get("STUDENT_CHECKPOINT", "")
MAP = "CactusValleyLE"
MINUTES = 3


class TimedStudent(Student):
    times: list[float]

    async def on_step(self, iteration: int) -> None:
        if not hasattr(self, "times"):
            self.times = []
        t = time.perf_counter()
        await super().on_step(iteration)
        self.times.append(time.perf_counter() - t)


async def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if CHECKPOINT:
        net, _ = load_net(Path(CHECKPOINT), device)
    else:
        net = CommandNet(NetConfig(n_styles=4)).to(device).eval()
    bot = TimedStudent(net, style=1, seed=0)
    try:
        result = await play_game(MAP, [Bot(Race.Zerg, bot, name="student"),
                                       Computer(Race.Terran, Difficulty.VeryEasy)], MINUTES * 60)
    finally:
        kill_all_games()
    times = sorted(bot.times)
    print(f"result {result}, {len(times)} steps, step time median {times[len(times) // 2] * 1000:.1f} ms, "
          f"p95 {times[int(len(times) * 0.95)] * 1000:.1f} ms")
    print("stats", dict(bot.stats))
    assert bot.stats["steps"] > 100


if __name__ == "__main__":
    asyncio.run(main())
