"""Roach/Ravager 2-base timing teacher (+1 Missile + Roach Speed), with 3rd-base Hydra follow-up."""

from __future__ import annotations

from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId

from hannibal.teachers.common import BaseZergTeacher, StepPlan


class RoachTimingTeacher(BaseZergTeacher):
    name = "roach_timing"
    attack_supply = 66.0

    async def decide_style(self, plan: StepPlan) -> None:
        threats = self._enemy_threats_near_base(28.0)
        combat_sup = self._combat_supply()
        under_attack = bool(threats) and self._enemy_power(threats) > max(3.0, combat_sup * 0.35)

        pool = self.structures(UnitTypeId.SPAWNINGPOOL)
        warren = self.structures(UnitTypeId.ROACHWARREN)
        hydra_den = self.structures(UnitTypeId.HYDRALISKDEN)
        evo = self.structures(UnitTypeId.EVOLUTIONCHAMBER)
        lair_or_hive = self.structures.of_type({UnitTypeId.LAIR, UnitTypeId.HIVE})

        drones = self._drone_count()
        bases = self._hatchery_count()
        roaches = self.units(UnitTypeId.ROACH).amount + int(self.already_pending(UnitTypeId.ROACH))
        ravagers = self.units(UnitTypeId.RAVAGER).amount + int(self.already_pending(UnitTypeId.RAVAGER))
        hydras = self.units(UnitTypeId.HYDRALISK).amount + int(self.already_pending(UnitTypeId.HYDRALISK))
        lings = self.units(UnitTypeId.ZERGLING).amount + int(self.already_pending(UnitTypeId.ZERGLING))

        # 2-base 44-drone timing wave first; only take 3rd/62 drones once timing army is strong.
        if bases >= 3 or combat_sup >= self.attack_supply or self._attacking:
            target_drones = 62
            target_bases = 4 if self.time > 520 else 3
            target_gas = 6 if bases >= 3 else 4
        else:
            target_drones = 44 if bases >= 2 else 20
            target_bases = 2
            if not pool.exists:
                target_gas = 0
            elif drones < 32:
                target_gas = 1
            elif drones < 39:
                target_gas = 2
            else:
                target_gas = 3

        # 1. Supply, workers, combat, spells.
        self._ensure_supply(plan)
        want_gas = self.vespene < (180 if drones < 24 else 480)
        self._saturate_workers(plan, want_gas=want_gas, max_gas_workers=target_gas * 3)
        self._cast_combat_spells(plan)
        self._manage_army(plan, attack_supply=self.attack_supply, keep_attack_supply=34.0)

        if plan.full:
            return

        # 2. Opening & expansions.
        if bases < target_bases and not under_attack:
            if (bases == 1 and drones >= 16) or (bases >= 2 and (combat_sup >= 48 or self.minerals >= 600)):
                await self._expand(plan, target_bases)
        if not self._has_or_pending(UnitTypeId.SPAWNINGPOOL) and (drones >= 17 or bases >= 2 or under_attack):
            if not await self._build_structure(plan, UnitTypeId.SPAWNINGPOOL, AbilityId.ZERGBUILD_SPAWNINGPOOL, respect_reserve=False):
                plan.reserve(200)
        if pool.exists and not self.gas_buildings and not self.already_pending(UnitTypeId.EXTRACTOR) and drones >= (19 if self.enemy_race == Race.Zerg else 17):
            self._build_extractor(plan, 1)
        if pool.ready:
            want_warren_drones = 20 if self.enemy_race == Race.Zerg else 26
            if not self._has_or_pending(UnitTypeId.ROACHWARREN) and (drones >= want_warren_drones or under_attack):
                if not await self._build_structure(plan, UnitTypeId.ROACHWARREN, AbilityId.ZERGBUILD_ROACHWARREN, respect_reserve=False):
                    if drones >= 30 or under_attack or combat_sup >= 3.0:
                        plan.reserve(150)
            if not self._has_or_pending(UnitTypeId.EVOLUTIONCHAMBER) and drones >= 34:
                await self._build_structure(plan, UnitTypeId.EVOLUTIONCHAMBER, AbilityId.ZERGBUILD_EVOLUTIONCHAMBER)
            self._build_extractor(plan, target_gas)

        # 3. Queens, safety defenses, then Lair -> Hydra Den.
        self._manage_queens_and_injects(plan, target_queens=min(max(2, bases + 1), 5))
        if warren.exists and not lair_or_hive and not self.already_pending(UnitTypeId.LAIR) and drones >= 38:
            if not self._try_morph_structure(plan, UnitTypeId.HATCHERY, UnitTypeId.LAIR, AbilityId.UPGRADETOLAIR_LAIR):
                if not under_attack and (not warren.ready or roaches >= 4 or combat_sup >= 8.0):
                    plan.reserve(150, 100)
        if lair_or_hive.ready and not self._has_or_pending(UnitTypeId.HYDRALISKDEN) and (bases >= 3 or self.time > 340):
            await self._build_structure(plan, UnitTypeId.HYDRALISKDEN, AbilityId.ZERGBUILD_HYDRALISKDEN)
        if lair_or_hive.ready and not self._has_or_pending(UnitTypeId.SPIRE) and self.enemy_structures and all(s.is_flying for s in self.enemy_structures):
            await self._build_structure(plan, UnitTypeId.SPIRE, AbilityId.ZERGBUILD_SPIRE)

        want_spores = self._enemy_has_air_or_cloak() or (self.time > 330 and self.enemy_race in (Race.Protoss, Race.Terran))
        total_queens = self.units(UnitTypeId.QUEEN).amount + int(self.already_pending(UnitTypeId.QUEEN))
        want_spines = 1 if (not warren.ready and (under_attack or (self.enemy_race == Race.Zerg and total_queens >= 1))) else 0
        await self._build_defenses(
            plan, want_spore_per_base=want_spores, want_spines=want_spines, respect_reserve=not under_attack,
        )

        # 5. Upgrades: +1/+2/+3 Missile, Roach Speed, Hydra Range/Speed, Armor.
        if warren.ready and lair_or_hive.ready and UpgradeId.GLIALRECONSTITUTION not in self.state.upgrades:
            self._try_research(plan, UnitTypeId.ROACHWARREN, AbilityId.RESEARCH_GLIALREGENERATION)
        if evo.ready:
            self._try_research(plan, UnitTypeId.EVOLUTIONCHAMBER, AbilityId.RESEARCH_ZERGMISSILEWEAPONS)
            if UpgradeId.ZERGMISSILEWEAPONSLEVEL1 in self.state.upgrades:
                self._try_research(plan, UnitTypeId.EVOLUTIONCHAMBER, AbilityId.RESEARCH_ZERGGROUNDARMOR)
        if hydra_den.ready:
            if not self._try_research(plan, UnitTypeId.HYDRALISKDEN, AbilityId.RESEARCH_GROOVEDSPINES):
                self._try_research(plan, UnitTypeId.HYDRALISKDEN, AbilityId.RESEARCH_MUSCULARAUGMENTS)

        if plan.full:
            return

        # 6. Drone up to 44 cleanly, then pump Roach/Ravager + Hydra follow-up.
        army_floor = 4.0 if self.enemy_race == Race.Zerg else 2.0
        if self.time >= 240:
            army_floor = 12.0 if self.time < 310 else 36.0
        need_army = under_attack or combat_sup < army_floor

        if need_army:
            ling_limit = 8 if self.enemy_race == Race.Zerg else 4
            if pool.ready and not warren.ready and lings < ling_limit:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_ZERGLING, max_count=(ling_limit - lings + 1) // 2, respect_reserve=not under_attack)
            if hydra_den.ready and self.vespene >= 50:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_HYDRALISK, max_count=6, respect_reserve=not under_attack)
            if warren.ready:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_ROACH, max_count=6, respect_reserve=not under_attack)

        if not under_attack:
            # After the timing, rebuild a defensive force before resuming the boom.
            saving_for_roach = warren.ready and combat_sup < army_floor and roaches < 6 and self.vespene >= 25 and self.minerals < 105
            if drones < target_drones and not saving_for_roach and (drones < 44 or combat_sup >= 36.0):
                self._train_drones(plan, target_drones)

            # Avoid spending the next drone's minerals on a roach mid-cycle.
            if drones < 44 and not need_army:
                plan.reserve(50)

            desired_ravagers = min(7, max(4, roaches // 3))
            if warren.ready and ravagers < desired_ravagers and roaches >= 4 and self.vespene >= 75:
                able_r = self.able(AbilityId.MORPHTORAVAGER_RAVAGER, self.units(UnitTypeId.ROACH).ready)
                can_m = plan.affordable_count(AbilityId.MORPHTORAVAGER_RAVAGER, min(desired_ravagers - ravagers, len(able_r)))
                if can_m > 0:
                    plan.add(AbilityId.MORPHTORAVAGER_RAVAGER, able_r[:can_m])

            if hydra_den.ready and hydras < max(20, roaches):
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_HYDRALISK, max_count=8)
            if warren.ready:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_ROACH, max_count=8)
            elif pool.ready and self.minerals >= 450:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_ZERGLING, max_count=6)

        # 7. Spare slots: creep spread and scouting.
        self._spread_creep(plan)
        self._scout(plan)
