"""Play scripted teachers without recording demos or loading a checkpoint.

SC2PATH=$PWD/StarCraftII python3 -m tools.teacher_benchmark roach_timing \
    --difficulty VeryHard CheatVision --race Terran --build Timing --games 3

For a 12-game schedule per teacher, pass --matrix --minutes 30. Each teacher
faces the same race, map and build at each difficulty.

Games run sequentially. The seed controls teacher decisions only. SC2 can vary
spawn positions and computer decisions between runs.
"""

import argparse
import asyncio
import csv
from collections import Counter
from itertools import product
from pathlib import Path

from sc2.data import AIBuild, Difficulty, Race, Result
from sc2.player import Bot, Computer

from hannibal.games import play_game
from hannibal.teachers import TEACHERS


DIFFICULTIES = ("VeryHard", "CheatVision", "CheatMoney", "CheatInsane")
RACES = ("Terran", "Zerg", "Protoss")
MAPS = ("AutomatonLE", "CatalystLE", "AcidPlantLE")
BUILDS = ("Timing", "Rush", "Macro", "Air")
COLUMNS = ("teacher", "difficulty", "race", "build", "map", "seed", "result", "duration",
           "executed", "not_executed", "refused")


def matrix():
    for d, difficulty in enumerate(DIFFICULTIES):
        for r, race in enumerate(RACES):
            yield difficulty, race, BUILDS[(d + r) % len(BUILDS)], MAPS[(d + r) % len(MAPS)]


async def benchmark(args):
    scenarios = matrix() if args.matrix else product(args.difficulty, args.race, [args.build], args.maps)
    for name, (difficulty, race, build, map_name) in product(args.teachers, scenarios):
        results = Counter()
        label = f"{name} vs {difficulty} {race} {build} on {map_name}"
        for seed in range(args.games):
            teacher = TEACHERS[name](seed=seed, strict=True)
            opponent = Computer(Race[race], Difficulty[difficulty], AIBuild[build])
            result = await play_game(map_name, [Bot(Race.Zerg, teacher, name=name), opponent], 60 * args.minutes)
            results[result] += 1
            stats = teacher.stats
            print(f"{label} game {seed + 1} {result.name} at {teacher.time_formatted} {dict(stats)}", flush=True)
            if args.csv:
                refused = sum(v for k, v in stats.items() if k.startswith("refused "))
                with args.csv.open("a", newline="") as file:
                    writer = csv.writer(file)
                    if not file.tell():
                        writer.writerow(COLUMNS)
                    writer.writerow((name, difficulty, race, build, map_name, seed, result.name,
                                     teacher.time_formatted, stats["executed"], stats["not_executed"], refused))
        print(f"{label}  {results[Result.Victory]}/{args.games} wins  {results[Result.Tie]} ties", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("teachers", nargs="+", choices=sorted(TEACHERS))
    parser.add_argument("--matrix", action="store_true", help="run the fixed 12-match schedule per teacher")
    parser.add_argument("--csv", type=Path, help="append each completed game to this CSV")
    parser.add_argument("--difficulty", nargs="+", choices=Difficulty.__members__)
    parser.add_argument("--race", nargs="+", choices=["Random", *RACES])
    parser.add_argument("--build", choices=AIBuild.__members__)
    parser.add_argument("--maps", nargs="+")
    parser.add_argument("--games", type=int, default=1, help="games per matchup and map")
    parser.add_argument("--minutes", type=int, default=45, help="game time limit")
    args = parser.parse_args()
    if args.games < 1 or args.minutes < 1:
        parser.error("games and minutes must be positive")
    if args.matrix and any((args.difficulty, args.race, args.build, args.maps)):
        parser.error("--matrix supplies its own difficulties, races, builds and maps")
    args.difficulty = args.difficulty or ["VeryHard"]
    args.race = args.race or ["Random"]
    args.build = args.build or "RandomBuild"
    args.maps = args.maps or ["AutomatonLE"]
    asyncio.run(benchmark(args))
