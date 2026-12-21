"""Evaluate unconditioned play and compare two-minute openings on matched maps."""
import argparse
import asyncio
import json
from pathlib import Path

import torch
from sc2.data import Difficulty, Race
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.ids.upgrade_id import UpgradeId
from sc2.player import Bot, Computer

from hannibal.games import allow_concurrent_games, kill_all_games, play_game
from hannibal.student import Student, load_net
from hannibal.teachers.base import Teacher


class ObservedStudent(Student):
    async def on_start(self):
        await super().on_start()
        self.opening = {}
        self.progress = {}

    async def on_step(self, iteration):
        if self.time < 121:
            for unit in self.structures:
                if unit.type_id == U.HATCHERY and unit.distance_to(self.start_location) < 5:
                    continue
                self.opening.setdefault(unit.type_id.name, round(self.time, 1))
            if self.time >= 119:
                self.opening.setdefault("workers_2m", self.supply_workers)
        minute = int(self.time // 60)
        if 1 <= minute <= 10 and minute not in self.progress:
            self.progress[minute] = {
                "workers": self.supply_workers,
                "army_supply": self.supply_army,
                "supply_used": self.supply_used,
                "supply_cap": self.supply_cap,
                "bases": self.townhalls.amount,
                "ready_bases": self.townhalls.ready.amount,
                "minerals": self.minerals,
                "vespene": self.vespene,
                "zerglings": self.units(U.ZERGLING).amount,
                "queens": self.units(U.QUEEN).amount,
                "roaches": self.units(U.ROACH).amount,
                "speed": UpgradeId.ZERGLINGMOVEMENTSPEED in self.state.upgrades,
            }
        await super().on_step(iteration)
        # Send the orders the way the teachers do: refusals are counted in the stats.
        await Teacher._send_orders(self)


async def benchmark(args):
    if args.parallel < 1:
        raise ValueError("--parallel must be positive")
    if args.output.exists():
        raise FileExistsError(f"Use a new output file for each benchmark: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    net, teachers = load_net(args.checkpoint, torch.device(args.device))
    cases = [("AutomatonLE", Race.Terran), ("CatalystLE", Race.Zerg), ("AcidPlantLE", Race.Protoss)]
    scenarios = [(0, Difficulty[name]) for name in ("Easy", "Medium", "Hard", "VeryHard")]
    if args.openings:
        scenarios = [(i, Difficulty.Easy) for i in range(1, len(teachers) + 1)]
    if args.paired:
        if not args.openings:
            raise ValueError("--paired requires --openings")
        cases = [("AutomatonLE", Race.Terran)] * 6
        scenarios = [(teachers.index(t) + 1, Difficulty.Easy) for t in ("ravager_allin", "roach_timing")]
    if args.crossed:
        # Every map with every race, so neither stands in for the other.
        cases = [(m, race) for m, _ in cases for _, race in cases]
    jobs = iter((style, diff, i, m, race) for style, diff in scenarios for i, (m, race) in enumerate(cases))

    async def slot(index):
        await asyncio.sleep(index * 2)
        for style, diff, i, m, race in jobs:
            seed = 2026 + i
            bot = ObservedStudent(net, style=style, seed=seed)
            result = await play_game(m, [Bot(Race.Zerg, bot), Computer(race, diff)], 123 if args.openings else 1800)
            row = dict(seed=seed, style=teachers[style - 1] if style else "none", difficulty=diff.name, race=race.name,
                       map=m, result=None if args.openings else result.name, seconds=round(bot.time),
                       opening=bot.opening, progress=bot.progress, stats=dict(bot.stats))
            with args.output.open("a") as f:
                print(json.dumps(row), file=f)
            print(row, flush=True)

    allow_concurrent_games()
    try:
        await asyncio.gather(*(slot(i) for i in range(args.parallel)))
    finally:
        kill_all_games()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--openings", action="store_true")
    parser.add_argument("--paired", action="store_true", help="compare two styles with matched policy seeds")
    parser.add_argument("--crossed", action="store_true", help="play every benchmark map against every race")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parallel", type=int, default=3)
    asyncio.run(benchmark(parser.parse_args()))
