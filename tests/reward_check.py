"""Live check of the reward's loss counting: plays out, in a real game, things that must
never pay, and prints the trade reward of each. Run by tests/test_teacher_game.py; exits
non-zero on a failure.

  - a building started and cancelled, or started and killed by our own zerglings;
  - our own queen attacked;
  - banelings exploding, on nothing and on the enemy: they must cost what they cost.
"""

import sys

from sc2 import maps
from sc2.data import Difficulty, Race
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.main import run_game
from sc2.player import Bot, Computer

from hannibal.actions import Command, MapGrid
from hannibal.execution import execute
from hannibal.scaffold import Scaffold

MAP = "AutomatonLE"
problems: list[str] = []


class Lab(Scaffold):
    def __init__(self):
        super().__init__()
        self.step = self.case = 0
        self.before = {}

    async def on_start(self):
        self.client.game_step = 4
        self.grid = MapGrid.from_game_info(self.game_info)
        self.reset_cumulative_stats()

    async def order(self, ability, units, target=None):
        if units:
            await execute(self, self.grid, Command(ability, tuple(u.tag for u in units), target))

    async def spawn(self, kind, count, where, owner=1):
        await self.client.debug_create_unit([[kind, count, where, owner]])

    async def start_and_cancel(self, ability, building, target, steps=45):
        if self.step == 1:
            await self.order(ability, self.workers.closest_n_units(self.start_location, 1), target)
        started = self.structures(building).not_ready
        if started:
            await self.order(A.CANCEL, started)
            self.done = True
        return self.step > steps

    async def on_step(self, iteration):
        self._compute_step_reward()
        self.step += 1
        near = self.start_location.towards(self.game_info.map_center, 13)
        far = self.start_location.towards(self.game_info.map_center, 22)
        if self.case == 0:
            if self.step == 2:
                await self.client.debug_all_resources()
                await self.client.debug_create_unit([
                    [U.SPAWNINGPOOL, 1, self.start_location.towards(self.game_info.map_center, -8), 1],
                    [U.ZERGLING, 12, far, 1], [U.QUEEN, 1, far, 1]])
            if self.step < 20:
                return
            self.next_case()
            return
        geyser = self.vespene_geyser.closest_to(self.start_location).tag
        lings = self.units(U.ZERGLING)
        if self.case == 1:
            over = await self.start_and_cancel(A.ZERGBUILD_EXTRACTOR, U.EXTRACTOR, geyser)
            self.finish(over, "extractor started and cancelled", 0, 30)
        elif self.case == 2:
            over = await self.start_and_cancel(A.ZERGBUILD_EVOLUTIONCHAMBER, U.EVOLUTIONCHAMBER, near)
            self.finish(over, "evolution chamber started and cancelled", 1, 60)
        elif self.case == 3:
            if self.step == 1:
                await self.order(A.ZERGBUILD_EVOLUTIONCHAMBER, self.workers.closest_n_units(near, 1), near)
            started = self.structures(U.EVOLUTIONCHAMBER)
            if started and self.step % 10 == 0:
                await self.order(A.ATTACK, lings, started.first.tag)
            self.done = self.done or bool(started)
            self.finish(self.done and not started, "evolution chamber killed by our zerglings", 125, 125)
        elif self.case == 4:
            queens = self.units(U.QUEEN).closer_than(15, far)
            if queens and self.step % 10 == 1:
                await self.order(A.ATTACK, lings, queens.first.tag)
            self.done = True
            self.finish(not queens, "our queen killed by our zerglings", 150, 150)
        elif self.case == 5:
            if self.step == 1:
                await self.spawn(U.BANELING, 4, far)
            if self.step == 8:
                await self.order(A.EXPLODE_EXPLODE, self.units(U.BANELING))
            self.done = True
            self.finish(self.step > 16, "4 banelings exploded on nothing", 300, 300)
        elif self.case == 6:
            spot = far.towards(self.game_info.map_center, 7)
            if self.step == 1:
                await self.spawn(U.BANELING, 8, far)
                await self.spawn(U.MARINE, 16, spot, 2)
            if self.step == 6:
                await self.order(A.ATTACK, self.units(U.BANELING), spot)
            # Some banelings survive if the marines are gone first: count the dead ones.
            left = self.units(U.BANELING).amount
            exploded = 75 * (8 - left)
            self.done = left <= 4
            self.finish(self.step > 30 and (not left or not self.enemy_units(U.MARINE)),
                        "banelings exploded on marines", exploded, exploded)
        else:
            await self.client.leave()

    def next_case(self):
        self.case += 1
        self.step = 0
        self.done = False
        self.before = dict(self._prev_metrics)

    def finish(self, over, name, least, most):
        """Compare the case's loss with what it should be, in resources."""
        if not over and self.step < 250:
            return
        now = self._prev_metrics
        lost = now["value_lost"] - self.before["value_lost"]
        trade = self._trade_reward(self.before, now)
        killed = now["value_killed"] - self.before["value_killed"]
        print(f"{name}: lost {lost:.0f}, killed {killed:.0f}, trade reward {trade:+.4f}", flush=True)
        if not self.done:
            problems.append(f"{name}: never happened")
        elif not least <= lost <= most:
            problems.append(f"{name}: lost {lost:.0f}, expected {least} to {most}")
        elif killed == 0 and trade > 0:
            problems.append(f"{name}: pays {trade:+.4f}")
        self.next_case()


if __name__ == "__main__":
    bot = Lab()
    run_game(maps.get(MAP), [Bot(Race.Zerg, bot), Computer(Race.Terran, Difficulty.VeryEasy)],
             realtime=False, random_seed=3)
    if bot.case < 7:
        problems.append(f"stopped at case {bot.case}")
    for problem in problems:
        print("PROBLEM:", problem)
    sys.exit(bool(problems))
