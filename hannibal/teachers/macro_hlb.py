"""3-base Zerg macro teacher: Ling/Bane/Hydra with heavy creep, upgrades, and Ultralisk Hive transition."""

from __future__ import annotations

from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId

from hannibal.teachers.common import BaseZergTeacher, StepPlan


class MacroHlbTeacher(BaseZergTeacher):
    name = "macro_hlb"

    async def decide_style(self, plan: StepPlan) -> None:
        threats = self._enemy_threats_near_base(28.0)
        combat_sup = self._combat_supply()
        under_attack = bool(threats) and self._enemy_power(threats) > max(3.5, combat_sup * 0.40)
        severe_attack = bool(threats) and self._enemy_power(threats) > max(5.0, combat_sup * 0.60)
        early_pressure = under_attack or (self.time < 300 and self._enemy_pressure_early())

        pool = self.structures(UnitTypeId.SPAWNINGPOOL)
        nest = self.structures(UnitTypeId.BANELINGNEST)
        hydra_den = self.structures(UnitTypeId.HYDRALISKDEN)
        pit = self.structures(UnitTypeId.INFESTATIONPIT)
        spire = self.structures(UnitTypeId.SPIRE)
        ultra_cavern = self.structures(UnitTypeId.ULTRALISKCAVERN)
        evos = self.structures(UnitTypeId.EVOLUTIONCHAMBER)
        lair = self.structures(UnitTypeId.LAIR)
        hive = self.structures(UnitTypeId.HIVE)
        lair_or_hive = self.structures.of_type({UnitTypeId.LAIR, UnitTypeId.HIVE})

        drones = self._drone_count()
        bases = self._hatchery_count()
        total_queens = self.units(UnitTypeId.QUEEN).amount + int(self.already_pending(UnitTypeId.QUEEN))
        lings = self.units(UnitTypeId.ZERGLING).amount + int(self.already_pending(UnitTypeId.ZERGLING))
        banes = self.units(UnitTypeId.BANELING).amount + int(self.already_pending(UnitTypeId.BANELING))
        hydras = self.units(UnitTypeId.HYDRALISK).amount + int(self.already_pending(UnitTypeId.HYDRALISK))
        ultras = self.units(UnitTypeId.ULTRALISK).amount + int(self.already_pending(UnitTypeId.ULTRALISK))
        corruptors = self.units(UnitTypeId.CORRUPTOR).amount + int(self.already_pending(UnitTypeId.CORRUPTOR))
        need_anti_capital_air = self._enemy_heavy_capital_air()

        # 3-base macro boom to 64 drones, 4th/5th/macro base, Speed/Bane/Hydra + Hive Ultralisks.
        target_bases = 6 if (self.minerals >= 700 and bases >= 4) else (5 if self.time > 540 else (4 if self.time > 360 else 3))
        target_drones = min(64, 22 * min(bases, 3) + 4)
        if not pool.exists:
            target_gas = 0
        elif drones < 32:
            target_gas = 1
        elif drones < 48 or not lair_or_hive.ready:
            target_gas = 2
        elif drones < 58 and not (pit.exists or hive.ready):
            target_gas = min(3, bases * 2)
        elif not hive.ready:
            target_gas = min(5, bases * 2)
        else:
            target_gas = min(7, bases * 2)

        # 1. Supply, workers, combat, spells.
        self._ensure_supply(plan)
        want_gas = self.vespene < (140 if drones < 28 else (320 if not hydra_den.exists else 520)) and not (under_attack and drones < 20)
        self._saturate_workers(plan, want_gas=want_gas, max_gas_workers=target_gas * 3)
        self._cast_combat_spells(plan)
        atk_sup = 72.0 if (pit.exists or self.time > 540) else 66.0
        self._manage_army(plan, attack_supply=atk_sup, keep_attack_supply=34.0)

        if plan.full:
            return

        # 2. Core early structure & Queen injects (Queens before expensive 3rd/tech reserves so injects never stall).
        if not self._has_or_pending(UnitTypeId.SPAWNINGPOOL) and (drones >= 17 or bases >= 2 or under_attack):
            if not await self._build_structure(plan, UnitTypeId.SPAWNINGPOOL, AbilityId.ZERGBUILD_SPAWNINGPOOL, respect_reserve=False):
                plan.reserve(200)
        have_spine = self._has_or_pending(UnitTypeId.SPINECRAWLER)
        if pool.exists and drones >= (19 if self.enemy_race == Race.Zerg else 17) and (self.enemy_race != Race.Zerg or have_spine or self.time > 155):
            self._build_extractor(plan, target_gas)

        # Hold minerals for first two Queens cleanly without stalling on other reserves.
        if pool.ready and total_queens < min(2, self.townhalls.ready.amount) and not severe_attack:
            plan.reserve(150)
        self._manage_queens_and_injects(plan, target_queens=min(6, max(2, bases + 2)))
        if plan.full:
            return

        # 2b. Opening expansions (ensure 2 Queens exist before locking minerals for 3rd/4th Hatchery).
        need_safe_3rd = combat_sup < (10.0 if (self.enemy_race == Race.Zerg or early_pressure) else 6.0)
        if bases < target_bases and not severe_attack:
            if bases == 1 and drones >= 16:
                await self._expand(plan, target_bases, reserve_when_waiting=True)
            elif bases == 2 and total_queens >= 2 and not need_safe_3rd and (drones >= 30 or self.minerals >= 500):
                await self._expand(plan, target_bases, reserve_when_waiting=True)
            elif bases == 3 and total_queens >= 2 and (
                (drones >= 54 and hydra_den.ready and combat_sup >= 42.0)
                or (self.minerals >= 600 and combat_sup >= 34.0)
            ):
                await self._expand(plan, target_bases, reserve_when_waiting=True)
            elif bases >= 4 and ((drones >= 58 and combat_sup >= 50.0) or self.minerals >= 600):
                await self._expand(plan, target_bases, reserve_when_waiting=(self.minerals >= 200))

        # Early safety Spores & Spine Crawler (avoid spending 150m+drone blindly vs passive non-Zerg macro).
        want_spores = self._enemy_has_air_or_cloak() or (self.time > 310 and self.enemy_race in (Race.Protoss, Race.Terran))
        if pool.ready and not hydra_den.ready and (under_attack or early_pressure or self.enemy_race == Race.Zerg):
            want_spines = 2 if (under_attack or early_pressure) and self.enemy_race != Race.Terran else 1
        else:
            want_spines = 0
        await self._build_defenses(
            plan,
            want_spore_per_base=want_spores,
            want_spines=want_spines,
            respect_reserve=not (under_attack or early_pressure),
        )

        # 3. Core early tech: Metabolic Boost + early Baneling Nest + Lair -> Hydra Den.
        if pool.ready and UpgradeId.ZERGLINGMOVEMENTSPEED not in self.state.upgrades and self.vespene >= 100:
            self._try_research(plan, UnitTypeId.SPAWNINGPOOL, AbilityId.RESEARCH_ZERGLINGMETABOLICBOOST, respect_reserve=False)

        if pool.ready and (self.enemy_race != Race.Zerg or have_spine or self.time > 165) and (drones >= 20 or early_pressure or self.enemy_race == Race.Zerg or hydra_den.exists):
            if not self._has_or_pending(UnitTypeId.BANELINGNEST):
                await self._build_structure(plan, UnitTypeId.BANELINGNEST, AbilityId.ZERGBUILD_BANELINGNEST)

        if pool.ready and (bases >= 3 or (drones >= 26 and not need_safe_3rd)) and not lair_or_hive and not self.already_pending(UnitTypeId.LAIR):
            if not self._try_morph_structure(plan, UnitTypeId.HATCHERY, UnitTypeId.LAIR, AbilityId.UPGRADETOLAIR_LAIR):
                if not under_attack and total_queens >= 2 and combat_sup >= 5.0:
                    plan.reserve(150, 100)

        if lair_or_hive.ready and not self._has_or_pending(UnitTypeId.HYDRALISKDEN):
            if not await self._build_structure(plan, UnitTypeId.HYDRALISKDEN, AbilityId.ZERGBUILD_HYDRALISKDEN, respect_reserve=False):
                if not under_attack:
                    plan.reserve(100, 100)

        if plan.full:
            return

        # 5. Economic boom + Hydra/Ling/Bane army (never reserve minerals for unit training!).
        army_floor = (
            3.0 if self.time < 200
            else (8.0 if drones < 30 else (20.0 if drones < 44 else (32.0 if not hydra_den.ready else 48.0)))
        )
        need_army = under_attack or combat_sup < army_floor
        ling_cap = (
            84
            if (self.minerals >= 450 and self.vespene < 200)
            else (
                min(52, max(22, hydras * 2 + 10))
                if hydra_den.ready
                else (min(46, max(16, drones)) if drones >= 28 else (18 if (self.enemy_race == Race.Zerg or early_pressure) else 12))
            )
        )

        if need_army:
            if nest.ready and lings >= 4 and banes < max(5, lings // 3) and self.vespene >= 25:
                able_b = self.able(AbilityId.MORPHZERGLINGTOBANELING_BANELING, self.units(UnitTypeId.ZERGLING).ready)
                can_b = plan.affordable_count(AbilityId.MORPHZERGLINGTOBANELING_BANELING, min(5, len(able_b)), respect_reserve=not under_attack)
                if can_b > 0:
                    plan.add(AbilityId.MORPHZERGLINGTOBANELING_BANELING, able_b[:can_b])
            if hydra_den.ready and self.vespene >= 50:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_HYDRALISK, max_count=6, respect_reserve=not under_attack)
            if pool.ready and (under_attack or (lings < ling_cap and (not hydra_den.ready or drones >= 50))):
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_ZERGLING, max_count=5 if not under_attack else 8, respect_reserve=not under_attack)

        if not severe_attack:
            safety_lings = 10 if self.enemy_race == Race.Zerg else (8 if early_pressure else 6)
            if pool.ready and lings < safety_lings and total_queens >= 1:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_ZERGLING, max_count=min(4, safety_lings - lings))

            # Prioritize reaching ~54 drones rapidly, without starving initial Hydralisks when Den finishes.
            saving_for_hydra = hydra_den.ready and hydras < 12 and self.vespene >= 50 and self.minerals < 150
            if drones < target_drones and not saving_for_hydra and (drones < 54 or combat_sup >= army_floor):
                self._train_drones(plan, target_drones)

            if ultra_cavern.ready and ultras < 4:
                if not self._train_larva_unit(plan, AbilityId.LARVATRAIN_ULTRALISK, max_count=2) and combat_sup >= 30.0:
                    plan.reserve(300, 200)

            if need_anti_capital_air and spire.ready and corruptors < 10 and self.vespene >= 100:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_CORRUPTOR, max_count=4)

            desired_banes = min(22, max(6, lings // 3))
            if nest.ready and banes < desired_banes and lings >= 6 and self.vespene >= 25:
                able_b = self.able(AbilityId.MORPHZERGLINGTOBANELING_BANELING, self.units(UnitTypeId.ZERGLING).ready)
                can_b = plan.affordable_count(
                    AbilityId.MORPHZERGLINGTOBANELING_BANELING,
                    min(desired_banes - banes, len(able_b), 6),
                )
                if can_b > 0:
                    plan.add(AbilityId.MORPHZERGLINGTOBANELING_BANELING, able_b[:can_b])

            if hydra_den.ready and hydras < 36 and self.vespene >= 50:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_HYDRALISK, max_count=8)

        if plan.full:
            return

        # 6. Double Evo, Hive Ultralisk follow-up (after core fighting force is up), and combat upgrades!
        if pool.ready and (hydra_den.exists or drones >= 44):
            evo_total = evos.amount + int(self.already_pending(UnitTypeId.EVOLUTIONCHAMBER))
            if evo_total < 2:
                await self._build_structure(plan, UnitTypeId.EVOLUTIONCHAMBER, AbilityId.ZERGBUILD_EVOLUTIONCHAMBER)

        if lair_or_hive.ready and hydra_den.exists:
            need_spire = need_anti_capital_air or (bool(self.enemy_structures) and all(s.is_flying for s in self.enemy_structures))
            if need_spire and not self._has_or_pending(UnitTypeId.SPIRE):
                await self._build_structure(plan, UnitTypeId.SPIRE, AbilityId.ZERGBUILD_SPIRE)
            if not self._has_or_pending(UnitTypeId.INFESTATIONPIT) and drones >= 58 and hydras >= 14 and combat_sup >= 52.0:
                if not await self._build_structure(plan, UnitTypeId.INFESTATIONPIT, AbilityId.ZERGBUILD_INFESTATIONPIT):
                    if not under_attack:
                        plan.reserve(100, 100)
        if pit.ready and lair.ready and not hive and not self.already_pending(UnitTypeId.HIVE) and combat_sup >= 56.0:
            if not self._try_morph_structure(plan, UnitTypeId.LAIR, UnitTypeId.HIVE, AbilityId.UPGRADETOHIVE_HIVE):
                if not under_attack:
                    plan.reserve(200, 150)
        if hive.ready and not self._has_or_pending(UnitTypeId.ULTRALISKCAVERN):
            if not await self._build_structure(plan, UnitTypeId.ULTRALISKCAVERN, AbilityId.ZERGBUILD_ULTRALISKCAVERN):
                if not under_attack:
                    plan.reserve(150, 200)

        upg_bypass = not under_attack and self.vespene >= 150
        if pool.ready:
            if UpgradeId.ZERGLINGMOVEMENTSPEED not in self.state.upgrades:
                self._try_research(plan, UnitTypeId.SPAWNINGPOOL, AbilityId.RESEARCH_ZERGLINGMETABOLICBOOST, respect_reserve=not upg_bypass)
            elif hive.ready and combat_sup >= 40:
                self._try_research(plan, UnitTypeId.SPAWNINGPOOL, AbilityId.RESEARCH_ZERGLINGADRENALGLANDS, respect_reserve=not upg_bypass)
        if nest.ready and lair_or_hive.ready and (combat_sup >= 18 or self.minerals >= 200):
            self._try_research(plan, UnitTypeId.BANELINGNEST, AbilityId.RESEARCH_CENTRIFUGALHOOKS, respect_reserve=not upg_bypass)
        if hydra_den.ready and (hydras >= 2 or self.minerals >= 200):
            if not self._try_research(plan, UnitTypeId.HYDRALISKDEN, AbilityId.RESEARCH_GROOVEDSPINES, respect_reserve=not upg_bypass):
                self._try_research(plan, UnitTypeId.HYDRALISKDEN, AbilityId.RESEARCH_MUSCULARAUGMENTS, respect_reserve=not upg_bypass)
        if evos.ready and (combat_sup >= 20 or self.minerals >= 200):
            if not self._try_research(plan, UnitTypeId.EVOLUTIONCHAMBER, AbilityId.RESEARCH_ZERGMISSILEWEAPONS, respect_reserve=not upg_bypass):
                if not self._try_research(plan, UnitTypeId.EVOLUTIONCHAMBER, AbilityId.RESEARCH_ZERGGROUNDARMOR, respect_reserve=not upg_bypass):
                    self._try_research(plan, UnitTypeId.EVOLUTIONCHAMBER, AbilityId.RESEARCH_ZERGMELEEWEAPONS, respect_reserve=not upg_bypass)
        if ultra_cavern.ready and (ultras >= 1 or self.minerals >= 300):
            if not self._try_research(plan, UnitTypeId.ULTRALISKCAVERN, AbilityId.RESEARCH_CHITINOUSPLATING):
                self._try_research(plan, UnitTypeId.ULTRALISKCAVERN, AbilityId.RESEARCH_ANABOLICSYNTHESIS)

        if not under_attack and pool.ready and lings < ling_cap and (drones >= 46 or self.minerals >= 350):
            self._train_larva_unit(plan, AbilityId.LARVATRAIN_ZERGLING, max_count=min(10, ling_cap - lings))

        # 7. Creep & scout.
        self._spread_creep(plan)
        self._scout(plan)
