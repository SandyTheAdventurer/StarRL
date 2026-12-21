"""Live check of the arch5 action API: plays the example teacher against the built-in AI
for a few game minutes, recording the game, and checks what only a game can show.
Run by tests/test_teacher_game.py; prints a report and exits non-zero on a failure.

Checks:
  - every ABILITIES entry exists in the game data with the target kind the table says;
  - the game's own remap table agrees with actions.fallback_generic;
  - observe() (with its ability query) stays fast;
  - the example teacher's commands are accepted and carried out, with no invalid ones;
  - the recording reads back step for step.
"""

import asyncio
import statistics
import sys
import tempfile
import time
from pathlib import Path

from sc2.data import Difficulty, Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.player import Bot, Computer, Human

from hannibal import actions as A
from hannibal.demos import Demo, DemoRecorder
from hannibal.games import allow_concurrent_games, kill_all_games, play_game
from hannibal.teachers.example import ExampleTeacher

GAME_SECONDS = 6 * 60
MAP = "AutomatonLE"
# Game data target kinds: 1 none, 2 point, 3 unit, 4 point or unit, 5 point or none.
ALLOWED = {
    A.Target.NONE: {1, 5},
    A.Target.POINT: {2, 4, 5},
    A.Target.UNIT: {3, 4},
    A.Target.ANY: {4},
}
problems: list[str] = []


class CheckedTeacher(ExampleTeacher):
    name = "example"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observe_ms: list[float] = []
        self.snap_targets = {}
        self.checked = False

    async def on_start(self):
        await super().on_start()
        for spec in A.ABILITIES[1:]:
            assert spec.ability is not None
            data = self.game_data.abilities.get(spec.ability.value)
            if data is None:
                problems.append(f"{spec.ability.name} is not in the game data")
                continue
            target = data._proto.target
            if target not in ALLOWED[spec.target]:
                problems.append(f"{spec.ability.name}: table says {spec.target.name}, game data says {target}")
        mismatched = []
        for ability in AbilityId:
            data = self.game_data.abilities.get(ability.value)
            remap = data._proto.remaps_to_ability_id if data is not None else 0
            if not remap:
                continue
            fallback = A.fallback_generic(ability)
            if fallback != ability and fallback.value != remap:
                mismatched.append(f"{ability.name}: fallback {fallback.name}, game {remap}")
        if mismatched:
            problems.append("fallback remaps disagree with the game: " + "; ".join(mismatched[:10]))

    def decide(self):
        """The example teacher, plus a hatchery 3 tiles off the natural and an extractor
        on a geyser that already has one, to exercise building snapping."""
        commands = super().decide()
        if self.time > 120 and "hatchery" not in self.snap_targets:
            # Save up for the hatchery: no larva spending meanwhile.
            commands = [c for c in commands if c.ability not in (
                AbilityId.LARVATRAIN_ZERGLING, AbilityId.LARVATRAIN_DRONE)]
        if len(commands) >= A.MAX_COMMANDS or not self.townhalls:
            return commands
        main = self.townhalls.first
        drones = self.workers.filter(lambda d: d.tag in self.tokens)
        if (self.time > 150 and self.townhalls.amount < 2 and not self.already_pending(UnitTypeId.HATCHERY)
                and self.minerals >= 300 and drones):
            natural = min((p for p in self.expansion_locations_list if p.distance_to(main) > 5),
                          key=lambda p: p.distance_to(main))
            builder = drones.closest_to(natural)
            if self.can(AbilityId.ZERGBUILD_HATCHERY, builder):
                self.snap_targets["hatchery"] = natural
                return commands + [A.Command(AbilityId.ZERGBUILD_HATCHERY, (builder.tag,),
                                             natural.offset((3.0, 2.0)))]
        geysers = self.vespene_geyser.closer_than(10, main)
        extractors = self.gas_buildings.amount + self.already_pending(UnitTypeId.EXTRACTOR)
        if self.time > 100 and extractors < 2 and geysers and drones and self.minerals >= 25:
            builder = drones.closest_to(geysers.first)
            if self.can(AbilityId.ZERGBUILD_EXTRACTOR, builder) and self.context is not None and geysers.first.tag in self.context.token_slot:
                # The second time, the first geyser is taken: it must snap to the other one.
                return commands + [A.Command(AbilityId.ZERGBUILD_EXTRACTOR, (builder.tag,), geysers.first.tag)]
        return commands

    async def on_step(self, iteration):
        start = time.perf_counter()
        await super().on_step(iteration)
        self.observe_ms.append((time.perf_counter() - start) * 1000)


async def main() -> int:
    allow_concurrent_games()
    with tempfile.TemporaryDirectory() as tmp:
        recorder = DemoRecorder(tmp, "example", held_out=0)
        teacher = CheckedTeacher(recorder=recorder, seed=1, strict=True)
        players: list[Bot | Computer | Human] = [
            Bot(Race.Zerg, teacher, name="example"), Computer(Race.Terran, Difficulty.VeryEasy)]
        try:
            result = await play_game(MAP, players, GAME_SECONDS)
        finally:
            kill_all_games()
        print(f"result {result}, game time {teacher.time:.0f} s, stats {dict(teacher.stats)}")
        ms = teacher.observe_ms
        print(f"step time: median {statistics.median(ms):.1f} ms, p95 {sorted(ms)[int(len(ms) * 0.95)]:.1f} ms, "
              f"max {max(ms):.1f} ms over {len(ms)} steps")
        if statistics.median(ms) > 40:
            problems.append(f"steps are slow: median {statistics.median(ms):.1f} ms")
        if teacher.stats["executed"] < 50:
            problems.append(f"only {teacher.stats['executed']} commands were carried out")
        natural = teacher.snap_targets.get("hatchery")
        hatcheries = teacher.structures(UnitTypeId.HATCHERY)
        if natural is None or not hatcheries.closer_than(0.5, natural):
            problems.append(f"no hatchery snapped onto the natural {natural}")
        extractors = teacher.structures(UnitTypeId.EXTRACTOR)
        print(f"hatcheries at {[h.position for h in hatcheries]}, {extractors.amount} extractors")
        if extractors.amount < 2:
            problems.append(f"{extractors.amount} extractors: the second one did not snap to a free geyser")
        if teacher.stats["invalid"]:
            problems.append(f"{teacher.stats['invalid']} invalid commands")

        files = list(Path(tmp).rglob("*.npz"))
        if len(files) != 1:
            problems.append(f"expected one recording, found {len(files)}")
        else:
            demo = Demo(files[0])
            size_mb = files[0].stat().st_size / 1e6
            per_minute = size_mb / max(teacher.time / 60, 1e-6)
            print(f"recording: {len(demo)} steps, {size_mb:.1f} MB ({per_minute:.1f} MB per game minute)")
            if len(demo) != teacher.stats["steps"]:
                problems.append(f"recording has {len(demo)} steps, the game had {teacher.stats['steps']}")
            commands = sum(len(A.unpack_commands(demo.commands(t))) for t in range(len(demo)))
            print(f"recorded commands: {commands}")
            if commands != teacher.stats["executed"] + teacher.stats["not_executed"]:
                problems.append("recorded command count differs from the commands issued")
            used = sorted({int(a) for a in demo.arrays["ability"].ravel() if a})
            print("abilities used:", [str(A.ABILITIES[i].ability) for i in used])
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
