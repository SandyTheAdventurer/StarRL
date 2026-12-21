"""Early pressure openings with an economic transition if the opponent holds."""

from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.ids.upgrade_id import UpgradeId

from hannibal.teachers.common import StepPlan
from hannibal.teachers.macro_hlb import MacroHlbTeacher
from hannibal.teachers.roach_timing import RoachTimingTeacher


class SpeedlingFloodTeacher(MacroHlbTeacher):
    """Two hatcheries, one gas for speed, then spend every larva on lings."""

    name = "speedling_flood"

    async def decide_style(self, plan: StepPlan) -> None:
        if self.time >= 340 or self._enemy_has_air_or_cloak():
            await super().decide_style(plan)
            return
        drones = self._drone_count()
        bases = self._hatchery_count()
        pool = self.structures(U.SPAWNINGPOOL)
        rush = self._enemy_pressure_early()
        speed = UpgradeId.ZERGLINGMOVEMENTSPEED
        started = speed in self.state.upgrades or self.already_pending_upgrade(speed) > 0
        self._ensure_supply(plan)
        self._saturate_workers(plan, want_gas=not started, max_gas_workers=0 if started else 3)
        self._manage_army(plan, attack_supply=9, keep_attack_supply=3)
        if bases == 1 and drones >= 15 and not rush:
            await self._expand(plan, 2)
        if not self._has_or_pending(U.SPAWNINGPOOL) and (bases >= 2 or drones >= 17 or rush):
            if not await self._build_structure(plan, U.SPAWNINGPOOL, A.ZERGBUILD_SPAWNINGPOOL):
                plan.reserve(200)
        if pool and not started and drones >= 15:
            self._build_extractor(plan, 1)
        if pool.ready and not started and self.vespene >= 100:
            if not self._try_research(plan, U.SPAWNINGPOOL, A.RESEARCH_ZERGLINGMETABOLICBOOST):
                plan.reserve(100, 100)
        self._manage_queens_and_injects(plan, target_queens=2)
        if not rush or drones < 12:
            self._train_drones(plan, 22 if bases >= 2 else 17)
        if pool.ready:
            self._train_larva_unit(plan, A.LARVATRAIN_ZERGLING, respect_reserve=not rush)
        self._scout(plan)


class RavagerAllInTeacher(RoachTimingTeacher):
    """One-base roach pressure supported by two gases and early corrosive bile."""

    name = "ravager_allin"

    async def decide_style(self, plan: StepPlan) -> None:
        if self.time >= 360 or self._enemy_has_air_or_cloak():
            await super().decide_style(plan)
            return
        drones = self._drone_count()
        pool = self.structures(U.SPAWNINGPOOL)
        warren = self.structures(U.ROACHWARREN)
        self._ensure_supply(plan)
        self._saturate_workers(plan, want_gas=True, max_gas_workers=6)
        self._cast_combat_spells(plan)
        self._manage_army(plan, attack_supply=11, keep_attack_supply=4)
        if drones >= 14 and not self._has_or_pending(U.SPAWNINGPOOL):
            if not await self._build_structure(plan, U.SPAWNINGPOOL, A.ZERGBUILD_SPAWNINGPOOL):
                plan.reserve(200)
        if pool and drones >= 14:
            self._build_extractor(plan, 2 if drones >= 18 else 1)
        if pool.ready and not self._has_or_pending(U.ROACHWARREN):
            if not await self._build_structure(plan, U.ROACHWARREN, A.ZERGBUILD_ROACHWARREN):
                plan.reserve(150)
        self._manage_queens_and_injects(plan, target_queens=1)
        if self._enemy_pressure_early() and pool.ready and not warren.ready:
            self._train_larva_unit(plan, A.LARVATRAIN_ZERGLING, max_count=2, respect_reserve=False)
        self._train_drones(plan, 21)
        if warren.ready:
            roaches = self.units(U.ROACH).ready
            # Leave a front line and convert wounded roaches first.
            tags = self.able(A.MORPHTORAVAGER_RAVAGER, sorted(roaches, key=lambda r: r.health))
            count = plan.affordable_count(A.MORPHTORAVAGER_RAVAGER, min(len(tags), max(0, len(roaches) - 3)))
            if count:
                plan.add(A.MORPHTORAVAGER_RAVAGER, tags[:count])
            self._train_larva_unit(plan, A.LARVATRAIN_ROACH)
            if self.minerals > 350 and self.vespene < 25:
                self._train_larva_unit(plan, A.LARVATRAIN_ZERGLING, max_count=3)
        self._scout(plan)
