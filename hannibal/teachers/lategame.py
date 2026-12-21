"""Late-game Hive siege teacher: Roach/Hydra/Lurker defense into Brood Lord / Corruptor / Viper / Infestor."""

from __future__ import annotations

from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId

from hannibal.teachers.common import BaseZergTeacher, StepPlan


class LateGameTeacher(BaseZergTeacher):
    name = "lategame"

    def _corruptor_spray(self, plan: StepPlan) -> None:
        if plan.full or self.context is None:
            return
        corruptors = self.units(UnitTypeId.CORRUPTOR).ready
        if not corruptors or not self.enemy_structures:
            return
        air_threats = self.enemy_units.filter(lambda u: u.can_attack_air and not u.is_hallucination)
        valid_tokens = self.context.token_slot
        for c in corruptors:
            if not self.can(AbilityId.CAUSTICSPRAY_CAUSTICSPRAY, c):
                continue
            # Already spraying: a new order would restart the spray's damage ramp.
            if any(o.ability.id == AbilityId.CAUSTICSPRAY_CAUSTICSPRAY for o in c.orders):
                continue
            if air_threats.closer_than(12.0, c):
                continue
            targets = self.enemy_structures.closer_than(6.0, c).filter(
                lambda s: s.tag in valid_tokens and s.health >= 350
            )
            if targets:
                if plan.full:
                    return
                plan.add(AbilityId.CAUSTICSPRAY_CAUSTICSPRAY, (c.tag,), target=targets.first.tag)

    async def decide_style(self, plan: StepPlan) -> None:
        threats = self._enemy_threats_near_base(28.0)
        combat_sup = self._combat_supply()
        under_attack = bool(threats) and self._enemy_power(threats) > max(3.5, combat_sup * 0.40)
        severe_attack = bool(threats) and self._enemy_power(threats) > max(5.0, combat_sup * 0.60)
        early_pressure = under_attack or (self.time < 300 and self._enemy_pressure_early())

        pool = self.structures(UnitTypeId.SPAWNINGPOOL)
        warren = self.structures(UnitTypeId.ROACHWARREN)
        hydra_den = self.structures(UnitTypeId.HYDRALISKDEN)
        lurker_den = self.structures(UnitTypeId.LURKERDENMP)
        pit = self.structures(UnitTypeId.INFESTATIONPIT)
        spire = self.structures(UnitTypeId.SPIRE)
        gspire = self.structures(UnitTypeId.GREATERSPIRE)
        evo = self.structures(UnitTypeId.EVOLUTIONCHAMBER)
        lair = self.structures(UnitTypeId.LAIR)
        hive = self.structures(UnitTypeId.HIVE)
        lair_or_hive = self.structures.of_type({UnitTypeId.LAIR, UnitTypeId.HIVE})

        drones = self._drone_count()
        bases = self._hatchery_count()
        total_queens = self.units(UnitTypeId.QUEEN).amount + int(self.already_pending(UnitTypeId.QUEEN))
        roaches = self.units(UnitTypeId.ROACH).amount + int(self.already_pending(UnitTypeId.ROACH))
        ravagers = self.units(UnitTypeId.RAVAGER).amount + int(self.already_pending(UnitTypeId.RAVAGER))
        hydras = self.units(UnitTypeId.HYDRALISK).amount + int(self.already_pending(UnitTypeId.HYDRALISK))
        lurkers = (
            self.units.of_type({UnitTypeId.LURKERMP, UnitTypeId.LURKERMPBURROWED}).amount
            + int(self.already_pending(UnitTypeId.LURKERMP))
        )
        corruptors = self.units(UnitTypeId.CORRUPTOR).amount + int(self.already_pending(UnitTypeId.CORRUPTOR))
        broods = self.units(UnitTypeId.BROODLORD).amount + int(self.already_pending(UnitTypeId.BROODLORD))
        infestors = self.units(UnitTypeId.INFESTOR).amount + int(self.already_pending(UnitTypeId.INFESTOR))
        vipers = self.units(UnitTypeId.VIPER).amount + int(self.already_pending(UnitTypeId.VIPER))
        lings = self.units(UnitTypeId.ZERGLING).amount + int(self.already_pending(UnitTypeId.ZERGLING))

        # 3-base macro up to 68 drones, then 4th/5th base + Lurker / Brood Lord / Viper / Infestor.
        target_bases = 5 if self.time > 540 else (4 if self.time > 390 else 3)
        target_drones = min(68, 22 * min(bases, 3) + 6)
        if not pool.exists:
            target_gas = 0
        elif drones < 28:
            target_gas = 1
        elif drones < 42:
            target_gas = 2
        elif drones < 54:
            target_gas = 3
        else:
            target_gas = min(7, bases * 2)

        # 1. Supply, workers, combat, spells.
        self._ensure_supply(plan)
        want_gas = (self.vespene < 550) and not (under_attack and drones < 20)
        self._saturate_workers(plan, want_gas=want_gas, max_gas_workers=target_gas * 3)
        self._cast_combat_spells(plan)
        self._corruptor_spray(plan)
        self._manage_army(plan, attack_supply=68.0, keep_attack_supply=36.0)

        if plan.full:
            return

        # 2. Core Pool/Warren & Queen injects BEFORE Lair/HydraDen/3rd+4th base reserves.
        if not self._has_or_pending(UnitTypeId.SPAWNINGPOOL) and (drones >= 17 or bases >= 2 or under_attack):
            if not await self._build_structure(plan, UnitTypeId.SPAWNINGPOOL, AbilityId.ZERGBUILD_SPAWNINGPOOL, respect_reserve=False):
                plan.reserve(200)
        if pool.ready and total_queens < min(2, self.townhalls.ready.amount) and not severe_attack:
            plan.reserve(150)

        have_spine = self._has_or_pending(UnitTypeId.SPINECRAWLER)
        if pool.exists and drones >= (19 if self.enemy_race == Race.Zerg else 17) and (self.enemy_race != Race.Zerg or have_spine or self.time > 155):
            self._build_extractor(plan, target_gas)

        want_spine_first = (
            self.enemy_race == Race.Zerg
            and pool.ready
            and total_queens >= 1
            and not have_spine
            and not warren.ready
            and self.time < 220
        )
        want_warren_now = pool.ready and (drones >= 20 or self.enemy_race == Race.Zerg or early_pressure or under_attack) and not want_spine_first
        if want_warren_now and not self._has_or_pending(UnitTypeId.ROACHWARREN):
            if not await self._build_structure(plan, UnitTypeId.ROACHWARREN, AbilityId.ZERGBUILD_ROACHWARREN, respect_reserve=False):
                if total_queens >= 1 and lings >= 6:
                    plan.reserve(150)

        self._manage_queens_and_injects(plan, target_queens=min(max(2, bases + 1), 6))
        want_spores = self._enemy_has_air_or_cloak() or (self.time > 260 and self.enemy_race in (Race.Protoss, Race.Terran))
        want_spines = 1 if (pool.ready and not hydra_den.ready and (under_attack or early_pressure or self.enemy_race == Race.Zerg or self.time > 210)) else 0
        await self._build_defenses(
            plan,
            want_spore_per_base=want_spores,
            want_spines=want_spines,
            respect_reserve=not (under_attack or early_pressure or want_spine_first),
        )

        # 3. Expansions & Lair -> Hydra Den.
        need_2base_safety = (self.enemy_race == Race.Zerg or early_pressure) and combat_sup < 10.0
        if bases < target_bases and not severe_attack:
            if bases == 1 and drones >= 16:
                await self._expand(plan, target_bases, reserve_when_waiting=True)
            elif bases == 2 and total_queens >= 2 and not need_2base_safety and (drones >= 30 or self.minerals >= 460):
                await self._expand(plan, target_bases, reserve_when_waiting=True)
            elif bases >= 3 and total_queens >= 2 and (
                (drones >= 52 and (not hydra_den.ready or hydras >= 6 or combat_sup >= 26.0))
                or self.minerals >= 500
            ):
                await self._expand(plan, target_bases, reserve_when_waiting=(bases < 4 or self.minerals >= 200))

        if pool.ready and warren.exists and (bases >= 3 or (self.enemy_race == Race.Zerg and combat_sup >= 10.0)) and not lair_or_hive and not self.already_pending(UnitTypeId.LAIR) and drones >= 32:
            if not self._try_morph_structure(plan, UnitTypeId.HATCHERY, UnitTypeId.LAIR, AbilityId.UPGRADETOLAIR_LAIR):
                if not under_attack and bases >= 3:
                    plan.reserve(150, 100)

        if lair_or_hive.ready and not self._has_or_pending(UnitTypeId.HYDRALISKDEN):
            if not await self._build_structure(plan, UnitTypeId.HYDRALISKDEN, AbilityId.ZERGBUILD_HYDRALISKDEN):
                if not under_attack:
                    plan.reserve(100, 100)

        if plan.full:
            return

        # 5. Army & Drones (NEVER reserve minerals inside Roach/Hydra training!).
        army_floor = 3.0 if self.time < 180 else (10.0 if self.time < 260 else (24.0 if self.time < 360 else (48.0 if drones < 56 else 58.0)))
        need_army = under_attack or early_pressure or combat_sup < army_floor

        if need_army:
            if hydra_den.ready and self.vespene >= 50:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_HYDRALISK, max_count=6, respect_reserve=not under_attack)
            if warren.ready and roaches < (20 if (severe_attack or not hydra_den.ready) else 14):
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_ROACH, max_count=6, respect_reserve=not under_attack)
            elif pool.ready and ((under_attack and not warren.ready and lings < 10) or (not warren.ready and lings < 6)):
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_ZERGLING, max_count=4, respect_reserve=not under_attack)

        if not severe_attack:
            safety_lings = 10 if self.enemy_race == Race.Zerg else (8 if early_pressure else 6)
            if pool.ready and lings < safety_lings and not warren.ready and total_queens >= 1:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_ZERGLING, max_count=min(6, safety_lings - lings))

            saving_for_core = (
                (warren.ready and roaches < 6 and self.vespene >= 25 and self.minerals < 125)
                or (hydra_den.ready and hydras < 6 and self.vespene >= 50 and self.minerals < 150)
            )
            if drones < target_drones and not saving_for_core and (drones < 46 or combat_sup >= army_floor):
                self._train_drones(plan, target_drones)

            # Hive casters & Brood Lords.
            if gspire.ready and broods < 6 and corruptors > 0 and self.vespene >= 150:
                able_c = self.able(AbilityId.MORPHTOBROODLORD_BROODLORD, self.units(UnitTypeId.CORRUPTOR).ready)
                can_m = plan.affordable_count(AbilityId.MORPHTOBROODLORD_BROODLORD, min(6 - broods, len(able_c), 3))
                if can_m > 0:
                    plan.add(AbilityId.MORPHTOBROODLORD_BROODLORD, able_c[:can_m])

            if hive.ready and vipers < 2 and self.vespene >= 200:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_VIPER, max_count=2 - vipers)
            if pit.ready and infestors < 3 and self.vespene >= 150:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_INFESTOR, max_count=3 - infestors)

            # Morph Lurkers from Hydralisks & Ravagers from Roaches.
            if lurker_den.ready and lurkers < 10 and hydras >= 6 and self.vespene >= 100:
                able_h = self.able(AbilityId.MORPH_LURKER, self.units(UnitTypeId.HYDRALISK).ready)
                can_l = plan.affordable_count(AbilityId.MORPH_LURKER, min(10 - lurkers, len(able_h), 3))
                if can_l > 0:
                    plan.add(AbilityId.MORPH_LURKER, able_h[:can_l])
            if warren.ready and ravagers < 5 and roaches >= 4 and self.vespene >= 75 and drones >= 36:
                able_r = self.able(AbilityId.MORPHTORAVAGER_RAVAGER, self.units(UnitTypeId.ROACH).ready)
                can_rv = plan.affordable_count(AbilityId.MORPHTORAVAGER_RAVAGER, min(5 - ravagers, len(able_r), 2))
                if can_rv > 0:
                    plan.add(AbilityId.MORPHTORAVAGER_RAVAGER, able_r[:can_rv])

            desired_corruptors = 6 if gspire.ready else (4 if spire.ready else 0)
            if (spire.ready or gspire.ready) and corruptors < desired_corruptors and self.vespene >= 100:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_CORRUPTOR, max_count=desired_corruptors - corruptors)

            if hydra_den.ready and hydras < 30 and self.vespene >= 50:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_HYDRALISK, max_count=8)
            if warren.ready and roaches < (12 if not hydra_den.ready else 8):
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_ROACH, max_count=5)
            elif pool.ready and lings < 14 and self.minerals >= 450 and drones >= 48:
                self._train_larva_unit(plan, AbilityId.LARVATRAIN_ZERGLING, max_count=6)

        if plan.full:
            return

        # 6. Late tech & upgrades only after Roach/Hydra core reaches fighting strength.
        if lair_or_hive.ready and hydra_den.exists:
            if not self._has_or_pending(UnitTypeId.LURKERDENMP) and (hydras >= 4 or (drones >= 50 and combat_sup >= 32)):
                await self._build_structure(plan, UnitTypeId.LURKERDENMP, AbilityId.BUILD_LURKERDEN)
            if not self._has_or_pending(UnitTypeId.INFESTATIONPIT) and combat_sup >= 42 and (hydras >= 8 or drones >= 54):
                await self._build_structure(plan, UnitTypeId.INFESTATIONPIT, AbilityId.ZERGBUILD_INFESTATIONPIT)
            if pit.exists and not (spire.exists or gspire.exists or self.already_pending(UnitTypeId.SPIRE)) and combat_sup >= 46:
                await self._build_structure(plan, UnitTypeId.SPIRE, AbilityId.ZERGBUILD_SPIRE)

        if pool.ready and (hydra_den.exists or drones >= 44):
            if not self._has_or_pending(UnitTypeId.EVOLUTIONCHAMBER):
                await self._build_structure(plan, UnitTypeId.EVOLUTIONCHAMBER, AbilityId.ZERGBUILD_EVOLUTIONCHAMBER)

        if pit.ready and lair.ready and not hive and not self.already_pending(UnitTypeId.HIVE) and combat_sup >= 52:
            self._try_morph_structure(plan, UnitTypeId.LAIR, UnitTypeId.HIVE, AbilityId.UPGRADETOHIVE_HIVE)
        if hive.ready and spire.ready and not gspire and not self.already_pending(UnitTypeId.GREATERSPIRE):
            self._try_morph_structure(plan, UnitTypeId.SPIRE, UnitTypeId.GREATERSPIRE, AbilityId.UPGRADETOGREATERSPIRE_GREATERSPIRE)

        if warren.ready and lair_or_hive.ready and UpgradeId.GLIALRECONSTITUTION not in self.state.upgrades and (roaches >= 5 or self.minerals >= 220):
            self._try_research(plan, UnitTypeId.ROACHWARREN, AbilityId.RESEARCH_GLIALREGENERATION)
        if hydra_den.ready and (hydras >= 2 or self.minerals >= 220):
            if not self._try_research(plan, UnitTypeId.HYDRALISKDEN, AbilityId.RESEARCH_GROOVEDSPINES):
                self._try_research(plan, UnitTypeId.HYDRALISKDEN, AbilityId.RESEARCH_MUSCULARAUGMENTS)
        if lurker_den.ready and (lurkers >= 1 or self.minerals >= 220):
            if not self._try_research(plan, UnitTypeId.LURKERDENMP, AbilityId.LURKERDENRESEARCH_RESEARCHLURKERRANGE):
                self._try_research(plan, UnitTypeId.LURKERDENMP, AbilityId.RESEARCH_ADAPTIVETALONS)
        if evo.ready and (combat_sup >= 26 or self.minerals >= 220):
            if not self._try_research(plan, UnitTypeId.EVOLUTIONCHAMBER, AbilityId.RESEARCH_ZERGMISSILEWEAPONS):
                self._try_research(plan, UnitTypeId.EVOLUTIONCHAMBER, AbilityId.RESEARCH_ZERGGROUNDARMOR)
        if spire.ready and combat_sup >= 40:
            self._try_research(plan, UnitTypeId.SPIRE, AbilityId.RESEARCH_ZERGFLYERATTACK)
        elif gspire.ready and combat_sup >= 40:
            self._try_research(plan, UnitTypeId.GREATERSPIRE, AbilityId.RESEARCH_ZERGFLYERATTACK)

        # 7. Creep & scout.
        self._spread_creep(plan)
        self._scout(plan)
