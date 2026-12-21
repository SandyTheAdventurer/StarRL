"""Three-base ling/bane with a separate group of raiding Mutalisks."""

from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.ids.upgrade_id import UpgradeId

from hannibal.teachers.common import StepPlan
from hannibal.teachers.macro_hlb import MacroHlbTeacher


class MutaLingBaneTeacher(MacroHlbTeacher):
    name = "muta_ling_bane"

    def _combat_units(self):
        # Keep raiders out of the ground army's rally and retreat orders.
        return super()._combat_units().filter(lambda u: u.type_id != U.MUTALISK)

    def _raid(self, plan: StepPlan) -> None:
        flock = self.units(U.MUTALISK).ready
        if not flock or self._step_count % 6:
            return
        center = flock.center
        danger = self.enemy_units.filter(lambda e: e.can_attack_air).closer_than(10, center)
        towers = self.enemy_structures.of_type({U.MISSILETURRET, U.SPORECRAWLER, U.PHOTONCANNON}).ready
        workers = self.enemy_units.of_type({U.SCV, U.PROBE, U.DRONE}).closer_than(15, center)
        threatened = self._enemy_threats_near_base(18)
        if threatened and self._enemy_power(threatened) > max(4, self._combat_supply() * 0.5):
            target = threatened.closest_to(center).position
        elif len(flock) < 5 or len(danger) >= len(flock) / 2 or towers.closer_than(8, center):
            target = self._rally_point()
            if center.distance_to(target) > 5:
                plan.add(A.MOVE, flock.tags, target=target)
            return
        elif workers:
            target = workers.closest_to(center).position
        else:
            bases = self._known_enemy_bases or self.enemy_start_locations
            if not bases:
                return
            # Rotate targets and approach from the far side of the mineral line.
            base = bases[int(self.time // 35) % len(bases)]
            target = base.towards(self.game_info.map_center, -4)
        available = [u.tag for u in flock if u.is_idle or u.distance_to(target) > 9]
        if available and self._step_count % 24 == 0:
            plan.add(A.ATTACK, available, target=target)

    async def decide_style(self, plan: StepPlan) -> None:
        # Reuse the speedling opening until two bases are injecting.
        drones = self._drone_count()
        if self.time < 160 or not self.structures(U.SPAWNINGPOOL).ready:
            await super().decide_style(plan)
            return
        bases = self._hatchery_count()
        danger = self._enemy_power(self._enemy_threats_near_base(25)) >= 4
        tech = self.structures.of_type({U.LAIR, U.HIVE})
        spire = self.structures(U.SPIRE)
        nest = self.structures(U.BANELINGNEST)
        lings = self.units(U.ZERGLING)
        banes = self.units(U.BANELING).amount + int(self.already_pending(U.BANELING))
        mutas = self.units(U.MUTALISK).amount + int(self.already_pending(U.MUTALISK))
        gas = 1 if drones < 26 else (2 if drones < 35 else min(2 * bases, 4 if drones < 48 else 6))
        self._ensure_supply(plan)
        self._saturate_workers(plan, want_gas=self.vespene < 700, max_gas_workers=gas * 3)
        self._raid(plan)
        self._manage_army(plan, attack_supply=35, keep_attack_supply=14)
        self._manage_queens_and_injects(plan, target_queens=min(5, bases + 1))
        if plan.full:
            return
        if not danger and bases < 4 and drones >= (16, 16, 32, 56)[bases]:
            await self._expand(plan, 4)
        self._build_extractor(plan, gas)
        if UpgradeId.ZERGLINGMOVEMENTSPEED not in self.state.upgrades:
            self._try_research(plan, U.SPAWNINGPOOL, A.RESEARCH_ZERGLINGMETABOLICBOOST)
        if not danger and drones >= 26 and not tech and not self.already_pending(U.LAIR):
            if not self._try_morph_structure(plan, U.HATCHERY, U.LAIR, A.UPGRADETOLAIR_LAIR):
                plan.reserve(150, 100)
        if tech.ready and not self._has_or_pending(U.SPIRE):
            if not await self._build_structure(plan, U.SPIRE, A.ZERGBUILD_SPIRE) and not danger:
                plan.reserve(200, 200)
        if not self._has_or_pending(U.BANELINGNEST) and (danger or drones >= 30):
            await self._build_structure(plan, U.BANELINGNEST, A.ZERGBUILD_BANELINGNEST)
        if nest.ready and tech.ready and spire:
            self._try_research(plan, U.BANELINGNEST, A.RESEARCH_CENTRIFUGALHOOKS)
        if nest.ready and len(lings) >= 6:
            tags = self.able(A.MORPHZERGLINGTOBANELING_BANELING, lings)
            need = max(0, min(16, len(lings) // 4) - banes)
            n = plan.affordable_count(A.MORPHZERGLINGTOBANELING_BANELING, min(need, len(tags)))
            if n:
                plan.add(A.MORPHZERGLINGTOBANELING_BANELING, tags[:n])
        if spire.ready and mutas < 18:
            self._train_larva_unit(plan, A.LARVATRAIN_MUTALISK, max_count=18 - mutas)
        if danger or self._combat_supply() < (5 if drones < 32 else 13):
            self._train_larva_unit(plan, A.LARVATRAIN_ZERGLING, max_count=4)
        if not danger or drones < 18:
            self._train_drones(plan, min(63, bases * 22))
        if drones >= 40 or self.minerals > 400:
            self._train_larva_unit(plan, A.LARVATRAIN_ZERGLING)
        self._cast_combat_spells(plan)
        self._spread_creep(plan)
        self._scout(plan)
