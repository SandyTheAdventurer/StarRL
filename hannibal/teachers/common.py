"""Shared Zerg macro, placement, army, and spell helpers for arch5 scripted teachers.

All orders flow exclusively through ``decide()`` as ``Command`` objects validated
against ``self.can()`` and ``self.context.token_slot``. Decisions inspect live game
state rather than local "what I ordered" flags so teachers also work under DAgger.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit

from hannibal.actions import ABILITIES, ABILITY_INDEX, MAX_COMMANDS, Command, Target
from hannibal.teachers.base import Teacher

# Steps after an order during which the next observation may not show it yet.
ORDER_SETTLE_STEPS = 2
# Orders on one geyser within the window after which it is left alone.
GEYSER_MAX_TRIES = 3
GEYSER_RETRY_WINDOW = 300   # steps, about 54 game seconds
# Minimum distance between the centres of two buildings ordered close together.
BUILD_SPACING = 4.0
BUILD_ABILITIES: frozenset[AbilityId] = frozenset(
    spec.ability for spec in ABILITIES if spec.kind == "build" and spec.ability is not None
)
TRANSFUSE_ABILITIES: frozenset[AbilityId] = frozenset({AbilityId.TRANSFUSION_TRANSFUSION})
# Casts a unit may be walking to; giving it a new order would cancel them.
SPELL_ABILITIES: frozenset[AbilityId] = frozenset(
    spec.ability for spec in ABILITIES if spec.kind == "spell" and spec.ability is not None
)
CREEP_TUMOR_ABILITIES: frozenset[AbilityId] = frozenset({
    AbilityId.BUILD_CREEPTUMOR, AbilityId.BUILD_CREEPTUMOR_QUEEN, AbilityId.BUILD_CREEPTUMOR_TUMOR,
})

ARMY_TYPES: frozenset[UnitTypeId] = frozenset({
    UnitTypeId.ZERGLING,
    UnitTypeId.BANELING,
    UnitTypeId.ROACH,
    UnitTypeId.RAVAGER,
    UnitTypeId.HYDRALISK,
    UnitTypeId.LURKERMP,
    UnitTypeId.LURKERMPBURROWED,
    UnitTypeId.MUTALISK,
    UnitTypeId.CORRUPTOR,
    UnitTypeId.BROODLORD,
    UnitTypeId.INFESTOR,
    UnitTypeId.INFESTORBURROWED,
    UnitTypeId.SWARMHOSTMP,
    UnitTypeId.VIPER,
    UnitTypeId.ULTRALISK,
})

TOWNHALL_TYPES: frozenset[UnitTypeId] = frozenset({
    UnitTypeId.HATCHERY,
    UnitTypeId.LAIR,
    UnitTypeId.HIVE,
})

IGNORED_ENEMY_TYPES: frozenset[UnitTypeId] = frozenset({
    UnitTypeId.LARVA,
    UnitTypeId.EGG,
    UnitTypeId.CREEPTUMOR,
    UnitTypeId.CREEPTUMORBURROWED,
    UnitTypeId.CREEPTUMORQUEEN,
    UnitTypeId.CREEPTUMORMISSILE,
    UnitTypeId.BROODLING,
    UnitTypeId.LOCUSTMP,
    UnitTypeId.LOCUSTMPFLYING,
    UnitTypeId.CHANGELING,
    UnitTypeId.CHANGELINGZEALOT,
    UnitTypeId.CHANGELINGMARINESHIELD,
    UnitTypeId.CHANGELINGMARINE,
    UnitTypeId.CHANGELINGZERGLING,
    UnitTypeId.CHANGELINGZERGLINGWINGS,
    UnitTypeId.ADEPTPHASESHIFT,
    UnitTypeId.KD8CHARGE,
})

# Non-army units excluded from army strength tracking (handled separately if needed).
_SPOTTER_ENEMY_TYPES: frozenset[UnitTypeId] = frozenset({
    UnitTypeId.OVERLORD,
    UnitTypeId.OVERSEER,
    UnitTypeId.OVERLORDTRANSPORT,
    UnitTypeId.OBSERVER,
    UnitTypeId.OBSERVERSIEGEMODE,
})

NON_COMBAT_ENEMY_TYPES: frozenset[UnitTypeId] = frozenset({
    UnitTypeId.DRONE,
    UnitTypeId.SCV,
    UnitTypeId.PROBE,
    UnitTypeId.OVERLORD,
    UnitTypeId.OVERSEER,
    UnitTypeId.OVERLORDTRANSPORT,
    UnitTypeId.OBSERVER,
    UnitTypeId.OBSERVERSIEGEMODE,
    UnitTypeId.MULE,
    UnitTypeId.INTERCEPTOR,
})

DEFENSIVE_STRUCTURE_TYPES: frozenset[UnitTypeId] = frozenset({
    UnitTypeId.PLANETARYFORTRESS,
    UnitTypeId.BUNKER,
    UnitTypeId.PHOTONCANNON,
    UnitTypeId.SPINECRAWLER,
    UnitTypeId.SHIELDBATTERY,
})

# Baseline (ground_dps, air_dps) reflecting bonus-tag damage / implicit weapon / healing sustain.
BASE_DPS_OVERRIDE: dict[UnitTypeId, tuple[float, float]] = {
    UnitTypeId.BATTLECRUISER: (35.7, 22.3),
    UnitTypeId.CARRIER: (37.4, 37.4),
    UnitTypeId.BUNKER: (28.0, 28.0),
    UnitTypeId.MEDIVAC: (18.0, 0.0),
    UnitTypeId.RAVEN: (14.0, 14.0),
    UnitTypeId.ORACLE: (24.0, 0.0),
    UnitTypeId.BANELING: (22.0, 0.0),
    UnitTypeId.WIDOWMINE: (16.0, 16.0),
    UnitTypeId.WIDOWMINEBURROWED: (20.0, 20.0),
    UnitTypeId.HIGHTEMPLAR: (16.0, 16.0),
    UnitTypeId.DISRUPTOR: (28.0, 0.0),
    UnitTypeId.INFESTOR: (16.0, 16.0),
    UnitTypeId.INFESTORBURROWED: (16.0, 16.0),
    UnitTypeId.VIPER: (16.0, 16.0),
    UnitTypeId.SENTRY: (8.4, 8.4),
    UnitTypeId.SHIELDBATTERY: (22.0, 22.0),
    UnitTypeId.QUEEN: (11.2, 12.6),
    UnitTypeId.IMMORTAL: (30.0, 0.0),
    UnitTypeId.MARAUDER: (16.5, 0.0),
    UnitTypeId.SIEGETANKSIEGED: (26.0, 0.0),
    UnitTypeId.ARCHON: (28.0, 28.0),
    UnitTypeId.HELLIONTANK: (22.0, 0.0),
}

SPLASH_POWER_MULT: dict[UnitTypeId, float] = {
    UnitTypeId.COLOSSUS: 2.6,
    UnitTypeId.SIEGETANKSIEGED: 2.4,
    UnitTypeId.HIGHTEMPLAR: 2.2,
    UnitTypeId.DISRUPTOR: 2.2,
    UnitTypeId.LURKERMPBURROWED: 2.2,
    UnitTypeId.LIBERATORAG: 1.85,
    UnitTypeId.BANELING: 1.8,
    UnitTypeId.ARCHON: 1.75,
    UnitTypeId.WIDOWMINEBURROWED: 1.65,
    UnitTypeId.ULTRALISK: 1.45,
    UnitTypeId.BROODLORD: 1.4,
    UnitTypeId.PLANETARYFORTRESS: 1.4,
    UnitTypeId.HELLIONTANK: 1.45,
    UnitTypeId.THOR: 1.35,
    UnitTypeId.THORAP: 1.3,
    UnitTypeId.CARRIER: 1.35,
    UnitTypeId.IMMORTAL: 1.35,
    UnitTypeId.HELLION: 1.2,
    UnitTypeId.RAVAGER: 1.15,
}

HIGH_VALUE_ABDUCT_TYPES: frozenset[UnitTypeId] = frozenset({
    UnitTypeId.SIEGETANKSIEGED,
    UnitTypeId.SIEGETANK,
    UnitTypeId.THOR,
    UnitTypeId.THORAP,
    UnitTypeId.BATTLECRUISER,
    UnitTypeId.LIBERATORAG,
    UnitTypeId.COLOSSUS,
    UnitTypeId.CARRIER,
    UnitTypeId.TEMPEST,
    UnitTypeId.MOTHERSHIP,
    UnitTypeId.IMMORTAL,
    UnitTypeId.DISRUPTOR,
    UnitTypeId.BROODLORD,
    UnitTypeId.ULTRALISK,
    UnitTypeId.LURKERMPBURROWED,
    UnitTypeId.VIPER,
    UnitTypeId.INFESTOR,
})

HIGH_VALUE_BILE_TYPES: frozenset[UnitTypeId] = frozenset({
    UnitTypeId.SIEGETANKSIEGED,
    UnitTypeId.LIBERATORAG,
    UnitTypeId.LURKERMPBURROWED,
    UnitTypeId.BUNKER,
    UnitTypeId.PHOTONCANNON,
    UnitTypeId.SHIELDBATTERY,
    UnitTypeId.SPINECRAWLER,
    UnitTypeId.SPORECRAWLER,
    UnitTypeId.PYLON,
    UnitTypeId.IMMORTAL,
    UnitTypeId.STALKER,
    UnitTypeId.COLOSSUS,
    UnitTypeId.WIDOWMINEBURROWED,
    UnitTypeId.MISSILETURRET,
})

GAS_HARVEST_ABILITY_VALUES: frozenset[AbilityId] = frozenset({
    AbilityId.HARVEST_GATHER,
    AbilityId.HARVEST_GATHER_DRONE,
    AbilityId.HARVEST_RETURN,
    AbilityId.HARVEST_RETURN_DRONE,
})

# Supply weight heuristic for comparing army strength locally.
SUPPLY_BY_TYPE: dict[UnitTypeId, float] = {
    UnitTypeId.ZERGLING: 0.5,
    UnitTypeId.BANELING: 0.5,
    UnitTypeId.ROACH: 2.0,
    UnitTypeId.RAVAGER: 3.0,
    UnitTypeId.HYDRALISK: 2.0,
    UnitTypeId.LURKERMP: 3.0,
    UnitTypeId.LURKERMPBURROWED: 3.0,
    UnitTypeId.MUTALISK: 2.0,
    UnitTypeId.CORRUPTOR: 2.0,
    UnitTypeId.BROODLORD: 4.0,
    UnitTypeId.INFESTOR: 2.0,
    UnitTypeId.SWARMHOSTMP: 3.0,
    UnitTypeId.VIPER: 3.0,
    UnitTypeId.ULTRALISK: 6.0,
}

# Build / unit / morph resource costs (minerals, vespene, supply_delta) used for
# within-step budget accounting so two commands in one step don't over-spend.
COSTS: dict[AbilityId, tuple[int, int, int]] = {
    AbilityId.LARVATRAIN_DRONE: (50, 0, 1),
    AbilityId.LARVATRAIN_OVERLORD: (100, 0, 0),
    AbilityId.LARVATRAIN_ZERGLING: (50, 0, 1),
    AbilityId.LARVATRAIN_ROACH: (75, 25, 2),
    AbilityId.LARVATRAIN_HYDRALISK: (100, 50, 2),
    AbilityId.LARVATRAIN_INFESTOR: (100, 150, 2),
    AbilityId.TRAIN_SWARMHOST: (100, 75, 3),
    AbilityId.LARVATRAIN_MUTALISK: (100, 100, 2),
    AbilityId.LARVATRAIN_CORRUPTOR: (150, 100, 2),
    AbilityId.LARVATRAIN_VIPER: (100, 200, 3),
    AbilityId.LARVATRAIN_ULTRALISK: (300, 200, 6),
    AbilityId.TRAINQUEEN_QUEEN: (150, 0, 2),
    AbilityId.MORPHZERGLINGTOBANELING_BANELING: (25, 25, 0),
    AbilityId.MORPHTORAVAGER_RAVAGER: (25, 75, 1),
    AbilityId.MORPH_LURKER: (50, 100, 1),
    AbilityId.MORPHTOBROODLORD_BROODLORD: (150, 150, 2),
    AbilityId.MORPH_OVERSEER: (50, 50, 0),
    AbilityId.UPGRADETOLAIR_LAIR: (150, 100, 0),
    AbilityId.UPGRADETOHIVE_HIVE: (200, 150, 0),
    AbilityId.UPGRADETOGREATERSPIRE_GREATERSPIRE: (100, 150, 0),
    AbilityId.ZERGBUILD_HATCHERY: (300, 0, 0),
    AbilityId.ZERGBUILD_EXTRACTOR: (25, 0, 0),
    AbilityId.ZERGBUILD_SPAWNINGPOOL: (200, 0, 0),
    AbilityId.ZERGBUILD_EVOLUTIONCHAMBER: (75, 0, 0),
    AbilityId.ZERGBUILD_ROACHWARREN: (150, 0, 0),
    AbilityId.ZERGBUILD_BANELINGNEST: (100, 50, 0),
    AbilityId.ZERGBUILD_HYDRALISKDEN: (100, 100, 0),
    AbilityId.BUILD_LURKERDEN: (100, 150, 0),
    AbilityId.ZERGBUILD_INFESTATIONPIT: (100, 100, 0),
    AbilityId.ZERGBUILD_SPIRE: (200, 200, 0),
    AbilityId.ZERGBUILD_ULTRALISKCAVERN: (150, 200, 0),
    AbilityId.ZERGBUILD_SPINECRAWLER: (100, 0, 0),
    AbilityId.ZERGBUILD_SPORECRAWLER: (75, 0, 0),
    AbilityId.RESEARCH_ZERGMELEEWEAPONS: (100, 100, 0),
    AbilityId.RESEARCH_ZERGMISSILEWEAPONS: (100, 100, 0),
    AbilityId.RESEARCH_ZERGGROUNDARMOR: (150, 150, 0),
    AbilityId.RESEARCH_ZERGFLYERATTACK: (100, 100, 0),
    AbilityId.RESEARCH_ZERGFLYERARMOR: (150, 150, 0),
    AbilityId.RESEARCH_BURROW: (100, 100, 0),
    AbilityId.RESEARCH_PNEUMATIZEDCARAPACE: (100, 100, 0),
    AbilityId.RESEARCH_ZERGLINGMETABOLICBOOST: (100, 100, 0),
    AbilityId.RESEARCH_ZERGLINGADRENALGLANDS: (200, 200, 0),
    AbilityId.RESEARCH_GLIALREGENERATION: (100, 100, 0),
    AbilityId.RESEARCH_TUNNELINGCLAWS: (100, 100, 0),
    AbilityId.RESEARCH_CENTRIFUGALHOOKS: (150, 150, 0),
    AbilityId.RESEARCH_GROOVEDSPINES: (100, 100, 0),
    AbilityId.RESEARCH_MUSCULARAUGMENTS: (100, 100, 0),
    AbilityId.HYDRALISKDENRESEARCH_RESEARCHFRENZY: (100, 100, 0),
    AbilityId.LURKERDENRESEARCH_RESEARCHLURKERRANGE: (150, 150, 0),
    AbilityId.RESEARCH_ADAPTIVETALONS: (150, 150, 0),
    AbilityId.RESEARCH_NEURALPARASITE: (150, 150, 0),
    AbilityId.RESEARCH_ANABOLICSYNTHESIS: (150, 150, 0),
    AbilityId.RESEARCH_CHITINOUSPLATING: (150, 150, 0),
}


class StepPlan:
    """Collects up to MAX_COMMANDS valid, non-overlapping commands for one step."""

    def __init__(self, bot: BaseZergTeacher):
        self.bot = bot
        self.minerals = float(bot.minerals)
        self.vespene = float(bot.vespene)
        self.supply_left = float(bot.supply_left)
        self.reserved_m = 0.0
        self.reserved_v = 0.0
        self.used_units: set[int] = set()
        self.commands: list[Command] = []
        # Build orders given this step, which the game state can't show yet.
        self.builds: list[tuple[AbilityId, Point2 | int]] = []

    @property
    def full(self) -> bool:
        return len(self.commands) >= MAX_COMMANDS

    @property
    def remaining(self) -> int:
        return MAX_COMMANDS - len(self.commands)

    def reserve(self, minerals: float, vespene: float = 0.0) -> None:
        """Hold minerals/gas for a high-priority structure/expansion later this step or next."""
        self.reserved_m = max(self.reserved_m, float(minerals))
        self.reserved_v = max(self.reserved_v, float(vespene))

    def affordable_count(self, ability: AbilityId, max_wanted: int, respect_reserve: bool = True) -> int:
        if max_wanted <= 0:
            return 0
        cost_m, cost_v, cost_s = COSTS.get(ability, (0, 0, 0))
        avail_m = max(0.0, self.minerals - (self.reserved_m if respect_reserve else 0.0))
        avail_v = max(0.0, self.vespene - (self.reserved_v if respect_reserve else 0.0))
        count = max_wanted
        if cost_m > 0:
            count = min(count, int(avail_m // cost_m))
        if cost_v > 0:
            count = min(count, int(avail_v // cost_v))
        if cost_s > 0:
            count = min(count, int(max(0.0, self.supply_left) // cost_s))
        return max(0, count)

    def add(
        self,
        ability: AbilityId,
        units: Iterable[int],
        target: int | Point2 | None = None,
        queued: bool = False,
    ) -> bool:
        """Validate and append one Command if a slot and resources remain."""
        if self.full or self.bot.context is None:
            return False
        index = ABILITY_INDEX.get(ability)
        if index is None:
            return False
        spec = ABILITIES[index]

        chosen: list[int] = []
        seen: set[int] = set()
        for raw in units:
            tag = int(raw)
            if tag in seen or tag in self.used_units:
                continue
            if self.bot.can(ability, tag):
                chosen.append(tag)
                seen.add(tag)

        if not chosen:
            return False
        if spec.kind == "build" and len(chosen) != 1:
            chosen = chosen[:1]

        if spec.target == Target.NONE:
            if target is not None:
                return False
        else:
            if target is None:
                return False
            if isinstance(target, (Point2, tuple)):
                if spec.target == Target.UNIT:
                    return False
            else:
                if int(target) not in self.bot.context.token_slot:
                    return False

        # Batch training/morphing costs scale with len(chosen); buildings/research cost 1x.
        mult = len(chosen) if spec.kind in ("train", "morph") else 1
        cost_m, cost_v, cost_s = COSTS.get(ability, (0, 0, 0))
        if self.minerals < cost_m * mult or self.vespene < cost_v * mult:
            return False
        if cost_s > 0 and self.supply_left < cost_s * mult:
            return False

        self.commands.append(Command(ability, tuple(chosen), target=target, queued=queued))
        self.used_units.update(chosen)
        self.minerals -= cost_m * mult
        self.vespene -= cost_v * mult
        if cost_s > 0:
            self.supply_left -= cost_s * mult
        return True


class BaseZergTeacher(Teacher):
    """Shared Zerg teacher infrastructure. Subclasses implement ``decide_style``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._step_count = 0
        self._known_enemy_bases: list[Point2] = []
        self._explored_expansions: set[tuple[int, int]] = set()
        self._seen_enemy_units: dict[int, tuple[UnitTypeId, float, Point2, float]] = {}
        self._peak_enemy_units: dict[int, tuple[UnitTypeId, float, Point2]] = {}
        self._peak_enemy_power: float = 0.0
        self._peak_enemy_time: float = -1.0
        self._last_attack_step = -100
        self._last_stage_step = -100
        self._last_rally_step = -100
        self._last_reinf_step = -100
        self._last_rebalance_step = -100
        self._last_scout_step = -100
        self._last_gas_adjust_step = -100
        self._last_burrow_step = -100
        self._last_queen_def_step = -100
        self._recent: dict[tuple[object, ...], int] = {}
        self._geyser_orders: dict[int, list[int]] = {}
        self._attacking = False
        self._retreating = False
        self._retreat_moving = False
        self._retreat_regrow_supply = 0.0
        self._retreat_start_step = -1000
        self._staging_active = False
        self._staging_start_step = -1000
        self._last_stage_done_step = -1000

    async def on_start(self) -> None:
        await super().on_start()
        self._step_count = 0
        self._known_enemy_bases = list(self.enemy_start_locations)
        self._explored_expansions = set()
        self._seen_enemy_units = {}
        self._peak_enemy_units = {}
        self._peak_enemy_power = 0.0
        self._peak_enemy_time = -1.0
        self._last_attack_step = -100
        self._last_stage_step = -100
        self._last_rally_step = -100
        self._last_reinf_step = -100
        self._last_rebalance_step = -100
        self._last_scout_step = -100
        self._last_gas_adjust_step = -100
        self._last_burrow_step = -100
        self._last_queen_def_step = -100
        self._recent: dict[tuple[object, ...], int] = {}
        self._geyser_orders: dict[int, list[int]] = {}
        self._attacking = False
        self._retreating = False
        self._retreat_moving = False
        self._retreat_regrow_supply = 0.0
        self._retreat_start_step = -1000
        self._staging_active = False
        self._staging_start_step = -1000
        self._last_stage_done_step = -1000

    def rebuild_state(self) -> None:
        """Reconstruct enemy tracking from visible game state (for DAgger)."""
        self._known_enemy_bases = []
        for s in self.enemy_structures:
            if not any(s.position.distance_to(p) < 10 for p in self._known_enemy_bases):
                self._known_enemy_bases.append(s.position)
        for p in self.enemy_start_locations:
            if not self.is_visible(p) and not any(p.distance_to(k) < 10 for k in self._known_enemy_bases):
                self._known_enemy_bases.append(p)
        self._explored_expansions = set()
        self._seen_enemy_units = {}
        self._peak_enemy_units = {}
        self._peak_enemy_power = 0.0
        self._peak_enemy_time = -1.0
        self._recent = {}
        self._geyser_orders = {}
        self._retreating = False
        self._retreat_moving = False
        self._retreat_regrow_supply = 0.0
        self._retreat_start_step = -1000
        self._staging_active = False
        self._staging_start_step = -1000
        self._last_stage_done_step = -1000
        self._record_seen_enemies()
        our_power = self._combat_power(self._combat_units())
        ref_enemy = self._remembered_enemy_power()
        self._attacking = self._combat_supply() >= 30.0 and (ref_enemy <= 0.0 or our_power >= ref_enemy * 1.15)

    async def on_unit_destroyed(self, unit_tag: int) -> None:
        await super().on_unit_destroyed(unit_tag)
        self._seen_enemy_units.pop(unit_tag, None)
        if unit_tag in self._peak_enemy_units:
            self._peak_enemy_units.pop(unit_tag, None)
            self._peak_enemy_power = sum(p for _, p, _ in self._peak_enemy_units.values())

    async def decide(self) -> list[Command]:
        self._step_count += 1
        self._update_enemy_intel()
        plan = StepPlan(self)
        await self.decide_style(plan)
        # Use spare actions for detection so movement never displaces production.
        if not plan.full and self._step_count % 12 == 0:
            self._escort_army(plan)
        return plan.commands

    async def decide_style(self, plan: StepPlan) -> None:
        raise NotImplementedError

    # An order shows up in the next observation, so only the step right after it
    # can't see it yet. These guards cover that gap for one kind of order each;
    # they are not there to space orders out.

    def _settling(self, key: tuple[object, ...]) -> bool:
        last = self._recent.get(key)
        return last is not None and self._step_count - last < ORDER_SETTLE_STEPS

    def _mark(self, key: tuple[object, ...]) -> None:
        self._recent[key] = self._step_count

    def _pending_builds(self, plan: StepPlan, ability: AbilityId | None = None) -> list[Point2 | int]:
        """Targets of build orders on their way: given this step, or drones walking there."""
        targets = [t for a, t in plan.builds if ability is None or a == ability]
        for w in self.workers:
            for o in w.orders:
                if o.target is None:
                    continue
                if o.ability.id == ability or (ability is None and o.ability.id in BUILD_ABILITIES):
                    targets.append(o.target)
        return targets

    @staticmethod
    def _busy_with(unit: Unit, abilities: frozenset[AbilityId]) -> bool:
        """Whether the unit's current orders include one of these abilities. A unit on
        its way to build or cast keeps the ability, so without this check it is picked
        again and its order replaced, every step (a drone given a roach warren and a
        spine crawler by turns, a queen re-sent to transfuse)."""
        return any(o.ability.id in abilities for o in unit.orders)

    def _free_builders(self, ability: AbilityId, plan: StepPlan) -> list[Unit]:
        """Mineral drones that can build now, aren't already heading to build something,
        and have no order yet this step."""
        return [
            w for w in self._mineral_workers()
            if self.can(ability, w) and w.tag not in plan.used_units and not self._busy_with(w, BUILD_ABILITIES)
        ]

    def _pending_build_points(self, plan: StepPlan, ability: AbilityId | None = None) -> list[Point2]:
        return [t for t in self._pending_builds(plan, ability) if isinstance(t, Point2)]

    # ------------------------------------------------------------------
    # Game-state helpers
    # ------------------------------------------------------------------

    def _visible_enemy_combat_units(self) -> list[Unit]:
        if not hasattr(self, "state") and "enemy_units" not in self.__dict__:
            return []
        return [
            u for u in self.enemy_units
            if u.type_id not in IGNORED_ENEMY_TYPES
            and u.type_id not in NON_COMBAT_ENEMY_TYPES
            and not getattr(u, "is_hallucination", False)
        ]

    def _record_seen_enemies(self) -> None:
        now = float(self.time) if (hasattr(self, "state") or "time" in type(self).__dict__) else 0.0
        for u in self._visible_enemy_combat_units():
            power = self._unit_combat_power(u)
            if power > 0.0:
                self._seen_enemy_units[u.tag] = (u.type_id, power, u.position, now)

        # Combine live/recent sightings so split detachments count together while keeping
        # the peak snapshot alive indefinitely even when the enemy drops out of vision.
        recent_units = {
            tag: info for tag, info in self._seen_enemy_units.items()
            if now - info[3] <= 25.0
        }
        recent_power = sum(info[1] for info in recent_units.values())
        if recent_power > self._peak_enemy_power:
            self._peak_enemy_units = {tag: (ut, p, pos) for tag, (ut, p, pos, _) in recent_units.items()}
            self._peak_enemy_power = recent_power
            self._peak_enemy_time = now

    def _update_enemy_intel(self) -> None:
        for s in self.enemy_structures:
            if not any(s.position.distance_to(p) < 10 for p in self._known_enemy_bases):
                self._known_enemy_bases.append(s.position)
        kept: list[Point2] = []
        for p in self._known_enemy_bases:
            if self.is_visible(p) and not self.enemy_structures.closer_than(10, p):
                continue
            kept.append(p)
        self._known_enemy_bases = kept
        for exp in self.expansion_locations_list:
            if self.is_visible(exp):
                self._explored_expansions.add((round(exp.x), round(exp.y)))
        self._record_seen_enemies()

    def _remembered_enemy_power(self) -> float:
        visible_power = self._combat_power(self._visible_enemy_combat_units())
        return max(self._peak_enemy_power, visible_power)

    @staticmethod
    def _unit_combat_power(unit: Unit) -> float:
        """Symmetric combat value scored by effective HP plus upgraded, ranged/splash DPS."""
        ut = unit.type_id
        if ut in IGNORED_ENEMY_TYPES or ut in NON_COMBAT_ENEMY_TYPES:
            return 0.0
        if getattr(unit, "is_hallucination", False):
            return 0.0
        if getattr(unit, "is_structure", False) and ut not in DEFENSIVE_STRUCTURE_TYPES:
            return 0.0
        if ut in DEFENSIVE_STRUCTURE_TYPES and not getattr(unit, "is_ready", True):
            return 0.0
        if ut == UnitTypeId.BUNKER and not getattr(unit, "is_active", True):
            return 0.0

        hp = float(getattr(unit, "health", 0.0) or 0.0)
        shield = float(getattr(unit, "shield", 0.0) or 0.0)
        armor_lvl = int(getattr(unit, "armor_upgrade_level", 0) or 0)
        shield_lvl = int(getattr(unit, "shield_upgrade_level", 0) or 0)
        atk_lvl = int(getattr(unit, "attack_upgrade_level", 0) or 0)
        ehp = hp * (1.0 + 0.06 * armor_lvl) + shield * (1.0 + 0.06 * shield_lvl)

        gdps = float(getattr(unit, "ground_dps", 0.0) or 0.0)
        adps = float(getattr(unit, "air_dps", 0.0) or 0.0)
        if ut in BASE_DPS_OVERRIDE:
            og, oa = BASE_DPS_OVERRIDE[ut]
            gdps = max(gdps, og)
            adps = max(adps, oa)
        eff_dps = (max(gdps, adps) + 0.2 * min(gdps, adps)) * (1.0 + 0.08 * atk_lvl)
        buffs = getattr(unit, "buffs", None)
        if buffs and (BuffId.STIMPACK in buffs or BuffId.STIMPACKMARAUDER in buffs):
            eff_dps *= 1.45

        grng = float(getattr(unit, "ground_range", 0.0) or 0.0)
        arng = float(getattr(unit, "air_range", 0.0) or 0.0)
        rng = max(grng, arng)
        splash = SPLASH_POWER_MULT.get(ut, 1.0)
        melee_adj = 0.6 if (0.0 < rng <= 1.5 and splash == 1.0) else 1.0
        rng_bonus = 1.0 + min(0.25, max(0.0, (rng - 4.0) * 0.03))
        return ehp + 5.0 * eff_dps * melee_adj * splash * rng_bonus

    @classmethod
    def _combat_power(cls, units: Iterable[Unit]) -> float:
        return sum(cls._unit_combat_power(u) for u in units)

    def _drone_count(self) -> int:
        return self.units(UnitTypeId.DRONE).amount + int(self.already_pending(UnitTypeId.DRONE))

    def _hatchery_count(self) -> int:
        # already_pending includes both travelling builders and unfinished structures.
        return self.townhalls.ready.amount + int(self.already_pending(UnitTypeId.HATCHERY))

    def _has_or_pending(self, unit_type: UnitTypeId) -> bool:
        return self.structures(unit_type).exists or self.already_pending(unit_type) > 0

    def _combat_units(self):
        return self.units.of_type(ARMY_TYPES).ready

    def _combat_supply(self) -> float:
        return sum(SUPPLY_BY_TYPE.get(u.type_id, 1.0) for u in self._combat_units())

    def _enemy_threats_near_base(self, radius: float = 28.0):
        if not self.townhalls or not self.enemy_units:
            return self.enemy_units.filter(lambda _: False)
        return self.enemy_units.filter(
            lambda u: (
                u.type_id not in IGNORED_ENEMY_TYPES
                and u.type_id not in _SPOTTER_ENEMY_TYPES
                and not u.is_hallucination
                and any(u.distance_to(th) <= radius for th in self.townhalls)
            )
        )

    @staticmethod
    def _enemy_power(enemies) -> float:
        total = 0.0
        for e in enemies:
            if e.type_id in IGNORED_ENEMY_TYPES or e.is_hallucination:
                continue
            if e.type_id in {UnitTypeId.DRONE, UnitTypeId.SCV, UnitTypeId.PROBE}:
                total += 0.35
            elif e.type_id in {UnitTypeId.OVERLORD, UnitTypeId.OVERSEER, UnitTypeId.OBSERVER}:
                continue
            else:
                total += max(1.0, (e.health + e.shield) / 70.0)
        return total

    def _enemy_pressure_early(self) -> bool:
        """True if significant enemy combat units are already visible early game."""
        combat = self.enemy_units.filter(
            lambda u: u.type_id not in IGNORED_ENEMY_TYPES
            and not u.is_hallucination
            and u.type_id not in {UnitTypeId.DRONE, UnitTypeId.SCV, UnitTypeId.PROBE, UnitTypeId.OVERLORD, UnitTypeId.OBSERVER}
        )
        return self._enemy_power(combat) >= 4.0

    def _enemy_has_air_or_cloak(self) -> bool:
        cloak_or_air = {
            UnitTypeId.ORACLE, UnitTypeId.VOIDRAY, UnitTypeId.PHOENIX, UnitTypeId.CARRIER,
            UnitTypeId.TEMPEST, UnitTypeId.DARKTEMPLAR, UnitTypeId.MOTHERSHIP,
            UnitTypeId.BANSHEE, UnitTypeId.LIBERATOR, UnitTypeId.LIBERATORAG,
            UnitTypeId.VIKINGFIGHTER, UnitTypeId.BATTLECRUISER, UnitTypeId.WIDOWMINE,
            UnitTypeId.WIDOWMINEBURROWED, UnitTypeId.MUTALISK, UnitTypeId.LURKERMP,
            UnitTypeId.LURKERMPBURROWED,
        }
        return self.enemy_units.of_type(cloak_or_air).exists or self.enemy_structures.of_type({
            UnitTypeId.STARGATE, UnitTypeId.STARPORT, UnitTypeId.STARPORTTECHLAB,
            UnitTypeId.DARKSHRINE, UnitTypeId.SPIRE, UnitTypeId.LURKERDENMP,
        }).exists

    def _enemy_heavy_capital_air(self) -> bool:
        heavy = self.enemy_units.of_type({
            UnitTypeId.CARRIER, UnitTypeId.TEMPEST, UnitTypeId.BATTLECRUISER,
            UnitTypeId.BROODLORD, UnitTypeId.VOIDRAY, UnitTypeId.MOTHERSHIP,
        })
        return heavy.amount >= 3

    def _forward_townhall(self) -> Unit | None:
        if not self.townhalls:
            return None
        enemy_ref = self.enemy_start_locations[0] if self.enemy_start_locations else self.game_info.map_center
        ready = self.townhalls.ready
        pool = ready if ready else self.townhalls
        return pool.closest_to(enemy_ref)

    def _rally_point(self) -> Point2:
        th = self._forward_townhall()
        if th is None:
            return self.start_location
        target_ref = self.enemy_start_locations[0] if self.enemy_start_locations else self.game_info.map_center
        return th.position.towards(target_ref, 6.5)

    def _gas_worker_tags(self) -> set[int]:
        gas_tags = {g.tag for g in self.gas_buildings}
        tags: set[int] = set()
        for w in self.workers:
            if w.is_carrying_vespene:
                tags.add(w.tag)
                continue
            if w.orders:
                o = w.orders[0]
                if o.target in gas_tags:
                    tags.add(w.tag)
        return tags

    def _mineral_workers(self) -> list[Unit]:
        gas_tags = self._gas_worker_tags()
        return [
            w for w in self.workers
            if w.tag not in gas_tags and not w.is_constructing_scv
        ]

    # ------------------------------------------------------------------
    # Economy, supply, queens, structures, upgrades
    # ------------------------------------------------------------------

    def _saturate_workers(self, plan: StepPlan, want_gas: bool = True, max_gas_workers: int = 18) -> None:
        if plan.full or self.context is None:
            return

        valid_tokens = self.context.token_slot
        patches_in_tokens = [p for p in self.mineral_field if p.tag in valid_tokens]
        if not patches_in_tokens:
            return

        # 1. Idle workers back to minerals.
        idle = [w for w in self.workers.idle if self.can(AbilityId.HARVEST_GATHER, w)]
        if idle:
            target_th = None
            under_sat = [
                th for th in self.townhalls.ready
                if th.assigned_harvesters < th.ideal_harvesters
            ]
            if under_sat:
                target_th = min(under_sat, key=lambda t: t.distance_to(idle[0]))
            elif self.townhalls:
                target_th = self.townhalls.closest_to(idle[0])
            anchor = target_th.position if target_th is not None else idle[0].position
            patch = min(patches_in_tokens, key=lambda p: p.distance_to(anchor))
            plan.add(AbilityId.HARVEST_GATHER, [w.tag for w in idle], target=patch.tag)

        if plan.full:
            return

        # 2. If mineral-starved or over-banking gas, pull excess gas workers back to minerals.
        gas_workers = self._gas_worker_tags()
        mineral_workers = [
            w for w in self._mineral_workers()
            if self.can(AbilityId.HARVEST_GATHER, w) and not w.is_carrying_minerals
        ]
        if not mineral_workers:
            mineral_workers = [w for w in self._mineral_workers() if self.can(AbilityId.HARVEST_GATHER, w)]
        total_mineral_workers = len(self._mineral_workers())
        # 2 & 3. Adjust gas staffing cleanly, throttling gas when minerals run dry vs gas banks.
        if self._step_count - self._last_gas_adjust_step >= 10:
            if self.vespene >= 700 and self.minerals < 250:
                eff_max_gas = 0
            elif self.vespene >= 450 and self.vespene > self.minerals + 250 and self.minerals < 400:
                eff_max_gas = min(max_gas_workers, 6)
            else:
                eff_max_gas = max_gas_workers

            over_gas = len(gas_workers) > eff_max_gas
            low_econ = total_mineral_workers < 24
            mineral_emergency = total_mineral_workers < 10 or (low_econ and not want_gas and self.minerals < 200)
            huge_gas_bank = self.vespene > self.minerals + 400 and self.minerals < 160
            if gas_workers and (mineral_emergency or over_gas or huge_gas_bank):
                pull = [
                    w for w in self.workers
                    if w.tag in gas_workers and not w.is_carrying_vespene and self.can(AbilityId.HARVEST_GATHER, w)
                ]
                if pull:
                    anchor = self.townhalls.first.position if self.townhalls else pull[0].position
                    patch = min(patches_in_tokens, key=lambda p: p.distance_to(anchor))
                    pull_limit = 6 if (over_gas or huge_gas_bank) else 3
                    if plan.add(AbilityId.HARVEST_GATHER, [w.tag for w in pull[:pull_limit]], target=patch.tag):
                        self._last_gas_adjust_step = self._step_count

            need_minerals_first = (low_econ and self.vespene > self.minerals + 250 and self.minerals < 250) or eff_max_gas == 0
            if (
                self._last_gas_adjust_step != self._step_count
                and want_gas and not need_minerals_first and self.gas_buildings.ready and total_mineral_workers >= 12
            ):
                gas_count = len(gas_workers)
                free = list(mineral_workers)
                for ext in self.gas_buildings.ready:
                    if plan.full or len(free) <= 8 or gas_count >= eff_max_gas:
                        break
                    if ext.tag not in valid_tokens:
                        continue
                    need = min(
                        max(0, ext.ideal_harvesters - ext.assigned_harvesters),
                        eff_max_gas - gas_count,
                        len(free) - 8,
                    )
                    if need > 0:
                        nearby = sorted(free, key=lambda w: w.distance_to(ext))[:need]
                        if plan.add(AbilityId.HARVEST_GATHER, [w.tag for w in nearby], target=ext.tag):
                            self._last_gas_adjust_step = self._step_count
                            gas_count += len(nearby)
                            sent = {w.tag for w in nearby}
                            free = [w for w in free if w.tag not in sent]

        if plan.full:
            return

        # 3. Periodically rebalance mineral saturation across bases.
        if self._step_count - self._last_rebalance_step >= 18 and self.townhalls.ready.amount >= 2:
            overs = [
                th for th in self.townhalls.ready
                if th.assigned_harvesters > th.ideal_harvesters + 1
            ]
            unders = [
                th for th in self.townhalls.ready
                if th.assigned_harvesters < th.ideal_harvesters
            ]
            if overs and unders:
                src = max(overs, key=lambda t: t.assigned_harvesters - t.ideal_harvesters)
                dst = min(unders, key=lambda t: t.assigned_harvesters - t.ideal_harvesters)
                dst_patches = [p for p in patches_in_tokens if p.distance_to(dst) <= 10.0]
                if dst_patches:
                    candidates = [
                        w for w in self._mineral_workers()
                        if w.distance_to(src) <= 10.0 and self.can(AbilityId.HARVEST_GATHER, w)
                    ]
                    move_n = min(
                        src.assigned_harvesters - src.ideal_harvesters,
                        dst.ideal_harvesters - dst.assigned_harvesters,
                        len(candidates),
                    )
                    if move_n > 0:
                        patch = min(dst_patches, key=lambda p: p.distance_to(dst))
                        if plan.add(AbilityId.HARVEST_GATHER, [w.tag for w in candidates[:move_n]], target=patch.tag):
                            self._last_rebalance_step = self._step_count

    def _ensure_supply(self, plan: StepPlan) -> None:
        if plan.full or self.supply_cap >= 200:
            return
        pending_ov = int(self.already_pending(UnitTypeId.OVERLORD))
        cap_with_pending = self.supply_cap + 8 * pending_ov
        if cap_with_pending >= 200:
            return

        # Opening 13 overlord.
        if self.supply_cap == 14:
            if self.supply_used < 13 or pending_ov >= 1:
                return
            headroom_needed = 1
        else:
            bases = max(1, self.townhalls.ready.amount)
            if self.supply_used < 20:
                buffer = 3
                max_parallel = 1
            elif self.supply_used < 34:
                buffer = 8
                max_parallel = 1
            elif self.supply_used < 48:
                buffer = 9
                max_parallel = 1 if self.supply_left > 2 else 2
            else:
                buffer = min(14, 4 * bases + 2)
                max_parallel = 2 if bases == 2 else 3
            effective_left = self.supply_left + 8 * pending_ov
            if effective_left > buffer or pending_ov >= max_parallel:
                return
            headroom_needed = 1 if (self.supply_left > 4 or max_parallel == 1) else 2

        able = self.able(AbilityId.LARVATRAIN_OVERLORD, self.larva)
        count = min(headroom_needed, plan.affordable_count(AbilityId.LARVATRAIN_OVERLORD, len(able), respect_reserve=False))
        if count > 0:
            plan.add(AbilityId.LARVATRAIN_OVERLORD, able[:count])
        elif pending_ov == 0 and (
            self.supply_cap == 14 or self.supply_left <= (2 if self.townhalls.ready.amount <= 1 else 4)
        ):
            plan.reserve(100)

    def _train_drones(self, plan: StepPlan, target_drones: int, respect_reserve: bool = True) -> bool:
        if plan.full:
            return False
        want = target_drones - self._drone_count()
        if want <= 0:
            return False
        able = self.able(AbilityId.LARVATRAIN_DRONE, self.larva)
        count = plan.affordable_count(
            AbilityId.LARVATRAIN_DRONE, min(want, len(able)), respect_reserve=respect_reserve
        )
        if count <= 0:
            return False
        return plan.add(AbilityId.LARVATRAIN_DRONE, able[:count])

    def _train_larva_unit(
        self, plan: StepPlan, ability: AbilityId, max_count: int = 8, respect_reserve: bool = True
    ) -> bool:
        if plan.full or max_count <= 0:
            return False
        able = self.able(ability, self.larva)
        count = plan.affordable_count(
            ability, min(max_count, len(able)), respect_reserve=respect_reserve
        )
        if count <= 0:
            return False
        return plan.add(ability, able[:count])

    def _manage_queens_and_injects(self, plan: StepPlan, target_queens: int) -> None:
        if plan.full or self.context is None:
            return
        pool_ready = self.structures(UnitTypeId.SPAWNINGPOOL).ready.exists
        if not pool_ready:
            return

        # 1. Inject hatcheries missing spawn larva timer (avoid re-issuing while Queen walks to cast).
        queens = self.units(UnitTypeId.QUEEN).ready
        if queens and self.townhalls.ready:
            valid_tokens = self.context.token_slot
            busy_targets = {
                o.target
                for qq in self.units(UnitTypeId.QUEEN)
                for o in qq.orders
                if o.ability.id == AbilityId.EFFECT_INJECTLARVA and isinstance(o.target, int)
            }
            uninjected = [
                th for th in self.townhalls.ready
                if th.tag in valid_tokens
                and th.tag not in busy_targets
                and not th.has_buff(BuffId.QUEENSPAWNLARVATIMER)
            ]
            if uninjected:
                injectable = [
                    q for q in queens
                    if self.can(AbilityId.EFFECT_INJECTLARVA, q)
                    and not any(o.ability.id == AbilityId.EFFECT_INJECTLARVA for o in q.orders)
                ]
                for q in injectable:
                    if plan.full or not uninjected:
                        break
                    th = min(uninjected, key=lambda h: h.distance_to(q))
                    if plan.add(AbilityId.EFFECT_INJECTLARVA, (q.tag,), target=th.tag):
                        uninjected.remove(th)

        if plan.full:
            return

        # 2. Transfuse injured high-value units/structures.
        if queens:
            healers = [
                q for q in queens
                if self.can(AbilityId.TRANSFUSION_TRANSFUSION, q) and not self._busy_with(q, TRANSFUSE_ABILITIES)
            ]
            if healers:
                # Patients another queen is already on her way to heal are taken.
                being_healed = {
                    o.target for q in queens for o in q.orders
                    if o.ability.id in TRANSFUSE_ABILITIES and isinstance(o.target, int)
                }
                valuable = [
                    u for u in (self._combat_units() | queens | self.townhalls.ready)
                    if u.tag in self.context.token_slot and u.health < u.health_max * 0.60 and u.health_max >= 120
                    and u.tag not in being_healed
                ]
                for q in healers:
                    near = [u for u in valuable if u.tag != q.tag and u.distance_to(q) <= 8.0]
                    if near:
                        patient = min(near, key=lambda u: u.health / max(1.0, u.health_max))
                        if plan.add(AbilityId.TRANSFUSION_TRANSFUSION, (q.tag,), target=patient.tag):
                            valuable.remove(patient)

        if plan.full:
            return

        # 3. Train queens up to target_queens (reserve once base army exists so every hatchery has an inject Queen).
        total_queens = queens.amount + int(self.already_pending(UnitTypeId.QUEEN))
        need = min(target_queens - total_queens, self.townhalls.ready.amount)
        if need > 0:
            able_hatches = self.able(AbilityId.TRAINQUEEN_QUEEN, self.townhalls.ready.idle)
            count = plan.affordable_count(
                AbilityId.TRAINQUEEN_QUEEN,
                min(need, len(able_hatches)),
                respect_reserve=(total_queens >= min(4, self.townhalls.ready.amount)),
            )
            if count > 0:
                plan.add(AbilityId.TRAINQUEEN_QUEEN, able_hatches[:count])
            elif (
                able_hatches
                and total_queens < min(4, self.townhalls.ready.amount)
                and (total_queens < 1 or self._combat_supply() >= 3.0)
                and not self._enemy_threats_near_base(20.0)
            ):
                plan.reserve(150)

    def _spread_creep(self, plan: StepPlan) -> None:
        if plan.full:
            return
        if not self.townhalls:
            return

        target_ref = self.enemy_start_locations[0] if self.enemy_start_locations else self.game_info.map_center
        # Ready tumors spread first, then spare queens with high energy.
        spreaders: list[tuple[Unit, float]] = []
        for t in self.structures.of_type({UnitTypeId.CREEPTUMOR, UnitTypeId.CREEPTUMORBURROWED}):
            if self.can(AbilityId.BUILD_CREEPTUMOR, t):
                spreaders.append((t, 8.5))

        if not spreaders:
            queens = self.units(UnitTypeId.QUEEN).ready
            if queens.amount > self.townhalls.ready.amount:
                for q in queens:
                    placing = any(o.ability.id in CREEP_TUMOR_ABILITIES for o in q.orders)
                    if q.energy >= 50 and not placing and self.can(AbilityId.BUILD_CREEPTUMOR, q):
                        spreaders.append((q, 6.0))

        if not spreaders:
            return

        planned = [
            Point2(o.target)
            for q in self.units(UnitTypeId.QUEEN)
            for o in q.orders
            if o.ability.id in CREEP_TUMOR_ABILITIES and not isinstance(o.target, int) and o.target is not None
        ]
        tumors = self.structures.of_type({UnitTypeId.CREEPTUMOR, UnitTypeId.CREEPTUMORBURROWED})
        self.rng.shuffle(spreaders)
        for unit, dist in spreaders:
            if plan.full:
                return
            base_dir = unit.position.towards(target_ref, dist)
            candidates = [base_dir]
            for angle_deg in (-35, 35, -70, 70):
                rad = math.radians(angle_deg)
                dx = base_dir.x - unit.position.x
                dy = base_dir.y - unit.position.y
                rx = unit.position.x + dx * math.cos(rad) - dy * math.sin(rad)
                ry = unit.position.y + dx * math.sin(rad) + dy * math.cos(rad)
                candidates.append(Point2((rx, ry)))

            for pt in candidates:
                if not self.in_map_bounds(pt):
                    continue
                if self.has_creep(pt) and self.in_pathing_grid(pt):
                    # Avoid stacking tumors right on top of each other.
                    if tumors.closer_than(5.0, pt) or any(pt.distance_to(p) < 5.0 for p in planned):
                        continue
                    if plan.add(AbilityId.BUILD_CREEPTUMOR, (unit.tag,), target=pt):
                        planned.append(pt)
                        break

    async def _next_free_expansion(self, plan: StepPlan) -> Point2 | None:
        taken = [th.position for th in self.townhalls] + [s.position for s in self.enemy_structures]
        taken += self._pending_build_points(plan, AbilityId.ZERGBUILD_HATCHERY)
        enemies = [u for u in self.enemy_units if u.type_id not in IGNORED_ENEMY_TYPES]
        candidates: list[Point2] = []
        for pos in self.expansion_locations_list:
            if any(pos.distance_to(t) < 8.5 for t in taken):
                continue
            if any(pos.distance_to(e.position) < 10.0 for e in enemies):
                continue
            candidates.append(pos)
        if not candidates:
            return None
        enemy_ref = self.enemy_start_locations[0] if self.enemy_start_locations else self.game_info.map_center
        candidates.sort(key=lambda p: p.distance_to(self.start_location) - 0.15 * p.distance_to(enemy_ref))
        for spot in candidates[:4]:
            if await self.can_place_single(AbilityId.ZERGBUILD_HATCHERY, spot):
                return spot
        return None

    async def _expand(self, plan: StepPlan, max_bases: int, reserve_when_waiting: bool = True) -> bool:
        if plan.full or self._hatchery_count() >= max_bases:
            return False
        if plan.affordable_count(AbilityId.ZERGBUILD_HATCHERY, 1, respect_reserve=False) <= 0:
            if reserve_when_waiting:
                plan.reserve(300)
            return False
        if self._settling(("expand",)):
            return False
        spot = await self._next_free_expansion(plan)
        if spot is None:
            return False
        workers = self._free_builders(AbilityId.ZERGBUILD_HATCHERY, plan)
        if not workers:
            return False
        builder = min(workers, key=lambda w: w.distance_to(spot))
        if plan.add(AbilityId.ZERGBUILD_HATCHERY, (builder.tag,), target=spot):
            plan.builds.append((AbilityId.ZERGBUILD_HATCHERY, spot))
            self._mark(("expand",))
            return True
        return False

    async def _building_spot(
        self, building: UnitTypeId, anchor_th: Unit | None = None, near_minerals: bool = False,
        avoid: list[Point2] | None = None,
    ) -> Point2 | None:
        if anchor_th is None:
            if not self.townhalls.ready:
                return None
            anchor_th = self.townhalls.ready.first
        ability = self.game_data.units[building.value].creation_ability.id

        # Base placement direction: behind mineral line for spores, opposite minerals for tech.
        minerals = self.mineral_field.closer_than(10.0, anchor_th)
        if minerals:
            min_center = minerals.center
            away = anchor_th.position - min_center
            norm = max(1e-3, math.hypot(away.x, away.y))
            ux, uy = away.x / norm, away.y / norm
            if near_minerals:
                base_pt = Point2((min_center.x - ux * 1.5, min_center.y - uy * 1.5))
            else:
                base_pt = Point2((anchor_th.position.x + ux * 6.5, anchor_th.position.y + uy * 6.5))
        else:
            base_pt = anchor_th.position.towards(self.game_info.map_center, 6.0)

        avoid = avoid or []

        def clear(pt: Point2) -> bool:
            return all(pt.distance_to(a) >= BUILD_SPACING for a in avoid)

        candidates = [base_pt] + [
            Point2((base_pt.x + r * math.cos(a), base_pt.y + r * math.sin(a)))
            for r in (3.0, 5.0, 7.0)
            for a in (k * math.pi / 4 for k in range(8))
        ]
        candidates = [pt for pt in candidates if clear(pt)]
        if candidates:
            ok = await self.can_place(ability, candidates)
            for pt, good in zip(candidates, ok):
                if good:
                    return pt
        spot = await self.find_placement(building, near=base_pt, max_distance=12, random_alternative=False, placement_step=2)
        return spot if spot is not None and clear(spot) else None

    async def _build_structure(
        self,
        plan: StepPlan,
        unit_type: UnitTypeId,
        ability: AbilityId,
        anchor_th: Unit | None = None,
        near_minerals: bool = False,
        respect_reserve: bool = True,
    ) -> bool:
        key: tuple[object, ...] = ("build", unit_type, anchor_th.tag if anchor_th is not None else None)
        if plan.full or self._settling(key):
            return False
        if plan.affordable_count(ability, 1, respect_reserve=respect_reserve) <= 0:
            return False
        workers = self._free_builders(ability, plan)
        if not workers:
            return False
        spot = await self._building_spot(
            unit_type, anchor_th=anchor_th, near_minerals=near_minerals,
            avoid=self._pending_build_points(plan),
        )
        if spot is None:
            return False
        builder = min(workers, key=lambda w: w.distance_to(spot))
        if plan.add(ability, (builder.tag,), target=spot):
            plan.builds.append((ability, spot))
            self._mark(key)
            return True
        return False

    def _build_extractor(self, plan: StepPlan, target_count: int) -> bool:
        if plan.full or self.context is None or self._settling(("extractor",)):
            return False
        current = self.gas_buildings.ready.amount + int(self.already_pending(UnitTypeId.EXTRACTOR))
        want = target_count - current
        if want <= 0:
            return False
        valid_tokens = self.context.token_slot
        taken = [g.position for g in self.gas_buildings]
        claimed = set(self._pending_builds(plan, AbilityId.ZERGBUILD_EXTRACTOR))
        # A geyser that took several orders and still has no extractor can't be built on
        # for now (seen on Acolyte LE: an order every 2 steps, nothing built). Leave it.
        recent = self._step_count - GEYSER_RETRY_WINDOW
        refused = {tag for tag, steps in self._geyser_orders.items()
                   if sum(st > recent for st in steps) >= GEYSER_MAX_TRIES}
        free_geysers = [
            g for th in self.townhalls.ready
            for g in self.vespene_geyser.closer_than(10.0, th)
            if g.tag in valid_tokens and g.tag not in claimed and g.tag not in refused
            and all(g.distance_to(p) > 1.0 for p in taken)
        ]
        built = 0
        for geyser in free_geysers[:want]:
            if plan.full or plan.affordable_count(AbilityId.ZERGBUILD_EXTRACTOR, 1) <= 0:
                break
            workers = self._free_builders(AbilityId.ZERGBUILD_EXTRACTOR, plan)
            if not workers:
                break
            builder = min(workers, key=lambda w: w.distance_to(geyser))
            if plan.add(AbilityId.ZERGBUILD_EXTRACTOR, (builder.tag,), target=geyser.tag):
                plan.builds.append((AbilityId.ZERGBUILD_EXTRACTOR, geyser.tag))
                tries = self._geyser_orders.setdefault(geyser.tag, [])
                tries[:] = [st for st in tries if st > recent] + [self._step_count]
                built += 1
        if built:
            self._mark(("extractor",))
        return built > 0

    def _try_research(
        self, plan: StepPlan, structure_type: UnitTypeId, ability: AbilityId, respect_reserve: bool = True
    ) -> bool:
        if plan.full or self._settling(("research", ability)):
            return False
        if respect_reserve and plan.reserved_m > 0 and plan.minerals < plan.reserved_m + 150:
            return False
        structs = self.structures(structure_type).ready.idle
        if not structs:
            return False
        able = [t for t in self.able(ability, structs) if t not in plan.used_units]
        if not able:
            return False
        if plan.add(ability, (able[0],)):
            self._mark(("research", ability))
            return True
        return False

    def _try_morph_structure(
        self, plan: StepPlan, source_type: UnitTypeId, target_type: UnitTypeId, ability: AbilityId,
        respect_reserve: bool = True,
    ) -> bool:
        if plan.full or self._has_or_pending(target_type):
            return False
        if respect_reserve and plan.affordable_count(ability, 1, respect_reserve=True) <= 0:
            return False
        sources = self.structures(source_type).ready.idle
        if not sources:
            return False
        able = self.able(ability, sources)
        if not able:
            return False
        return plan.add(ability, (able[0],))

    async def _build_defenses(
        self, plan: StepPlan, want_spore_per_base: bool, want_spines: int, respect_reserve: bool = True
    ) -> None:
        if plan.full or not self.structures(UnitTypeId.SPAWNINGPOOL).ready:
            return
        if want_spore_per_base:
            coming = self._pending_build_points(plan, AbilityId.ZERGBUILD_SPORECRAWLER)
            for th in self.townhalls.ready:
                if plan.full:
                    return
                if self.structures(UnitTypeId.SPORECRAWLER).closer_than(10.0, th):
                    continue
                if any(p.distance_to(th) < 10.0 for p in coming):
                    continue
                await self._build_structure(
                    plan, UnitTypeId.SPORECRAWLER, AbilityId.ZERGBUILD_SPORECRAWLER,
                    anchor_th=th, near_minerals=True, respect_reserve=respect_reserve,
                )
        if want_spines > 0:
            total_spines = self.structures(UnitTypeId.SPINECRAWLER).ready.amount + int(self.already_pending(UnitTypeId.SPINECRAWLER))
            if total_spines < want_spines:
                th = self._forward_townhall()
                if th is not None:
                    await self._build_structure(
                        plan, UnitTypeId.SPINECRAWLER, AbilityId.ZERGBUILD_SPINECRAWLER,
                        anchor_th=th, respect_reserve=respect_reserve,
                    )

    # ------------------------------------------------------------------
    # Scouting, army control, and spellcasting
    # ------------------------------------------------------------------

    def _escort_army(self, plan: StepPlan) -> None:
        """Keep one detector with the army and leave any spare at home."""
        detectors = self.units(UnitTypeId.OVERSEER).ready
        army = self._combat_units()
        if not detectors or not army:
            return
        # Anchor on an actual unit so a split army doesn't send the detector
        # into the empty space between reinforcements and the fighting force.
        rally = self._rally_point()
        if self._attacking:
            forward = sorted(army, key=lambda u: u.distance_to(rally), reverse=True)
            anchor = forward[len(forward) // 4]
        else:
            anchor = army.closest_to(army.center)
        target = anchor.position
        if target.distance_to(rally) > 5:
            target = target.towards(rally, 3)
        escort = detectors.closest_to(target)
        if escort.distance_to(target) > 4:
            plan.add(AbilityId.MOVE, (escort.tag,), target=target)

    def _scout(self, plan: StepPlan) -> None:
        if plan.full or self._step_count - self._last_scout_step < 25:
            return
        # Use only the starting overlord as a lookout. Sending every new
        # overlord to the enemy natural can cost several supply blocks in a row.
        if self.time < 30 and self._last_scout_step < 0:
            for ov in self.units(UnitTypeId.OVERLORD).idle:
                if self.can(AbilityId.MOVE, ov):
                    lookout = self.game_info.map_center.towards(self.start_location, 12)
                    if plan.add(AbilityId.MOVE, (ov.tag,), target=lookout):
                        self._last_scout_step = self._step_count
                        return
        # If multiple start locations haven't been seen yet, send an idle zergling to check.
        unseen_starts = [p for p in self.enemy_start_locations if p in self._known_enemy_bases and not self.is_visible(p)]
        if len(unseen_starts) > 1 and self.time > 90:
            lings = [u for u in self.units(UnitTypeId.ZERGLING).idle if self.can(AbilityId.MOVE, u)]
            if lings:
                ling = lings[0]
                target = self.rng.choice(unseen_starts)
                if plan.add(AbilityId.MOVE, (ling.tag,), target=target):
                    self._last_scout_step = self._step_count

    def _select_attack_target(self, army_center: Point2, has_anti_air: bool) -> Point2:
        enemies = self.enemy_units.filter(lambda u: u.type_id not in IGNORED_ENEMY_TYPES and not u.is_hallucination)
        if not has_anti_air:
            enemies = enemies.filter(lambda u: not u.is_flying)
        if enemies:
            near = enemies.closer_than(24.0, army_center)
            if near:
                near_ground = near.filter(lambda u: not u.is_flying)
                pool = near_ground if near_ground else near
                return pool.closest_to(army_center).position

        structs = self.enemy_structures if has_anti_air else self.enemy_structures.filter(lambda s: not s.is_flying)
        if structs:
            townhalls = structs.of_type({
                UnitTypeId.COMMANDCENTER, UnitTypeId.ORBITALCOMMAND, UnitTypeId.PLANETARYFORTRESS,
                UnitTypeId.NEXUS, UnitTypeId.HATCHERY, UnitTypeId.LAIR, UnitTypeId.HIVE,
            })
            pool = townhalls if townhalls else structs
            return pool.closest_to(army_center).position

        if enemies:
            return enemies.closest_to(army_center).position

        if self._known_enemy_bases:
            return min(self._known_enemy_bases, key=lambda p: p.distance_to(army_center))

        unexplored = [
            p for p in self.expansion_locations_list
            if (round(p.x), round(p.y)) not in self._explored_expansions
        ]
        if unexplored:
            return min(unexplored, key=lambda p: p.distance_to(army_center))

        grid = self.grid
        if grid is not None:
            return Point2((
                self.rng.uniform(grid.x0 + 4.0, grid.x0 + grid.width - 4.0),
                self.rng.uniform(grid.y0 + 4.0, grid.y0 + grid.height - 4.0),
            ))
        if self.expansion_locations_list:
            return self.rng.choice(self.expansion_locations_list)
        return self.game_info.map_center

    def _cast_combat_spells(self, plan: StepPlan) -> None:
        if plan.full or self.context is None:
            return
        valid_tokens = self.context.token_slot
        enemies = self.enemy_units.filter(
            lambda u: u.type_id not in IGNORED_ENEMY_TYPES and not u.is_hallucination
        )
        ground_enemies = enemies.filter(lambda u: not u.is_flying)
        air_enemies = enemies.filter(lambda u: u.is_flying)

        # 1. Lurkers: burrow when enemies in range, unburrow when clear (with hysteresis cooldown).
        lurkers_unburrowed = self.units(UnitTypeId.LURKERMP).ready
        if lurkers_unburrowed and ground_enemies:
            burrow_range = 10.5 if UpgradeId.LURKERRANGE in self.state.upgrades else 8.8
            to_burrow = [
                l.tag for l in lurkers_unburrowed
                if self.can(AbilityId.BURROWDOWN, l) and ground_enemies.closer_than(burrow_range, l)
            ]
            if to_burrow and plan.add(AbilityId.BURROWDOWN, to_burrow):
                self._last_burrow_step = self._step_count
        lurkers_burrowed = self.units(UnitTypeId.LURKERMPBURROWED)
        if lurkers_burrowed and self._step_count - self._last_burrow_step >= 18:
            to_unburrow = [
                l.tag for l in lurkers_burrowed
                if self.can(AbilityId.BURROWUP, l)
                and not (ground_enemies | self.enemy_structures).closer_than(15.0, l)
            ]
            if to_unburrow and plan.add(AbilityId.BURROWUP, to_unburrow):
                self._last_burrow_step = self._step_count

        if plan.full:
            return

        # 2. Ravagers: Corrosive Bile high-value targets or clumps.
        ravagers = self.units(UnitTypeId.RAVAGER).ready
        if ravagers and (ground_enemies or self.enemy_structures):
            bile_targets = ground_enemies | self.enemy_structures
            biled: set[int] = set()
            for rav in ravagers:
                if plan.full:
                    break
                # Mid-cast (its order is already a bile): leave it be. The ability check
                # below covers the cooldown, so no timer of our own is needed.
                if rav.orders and rav.orders[0].ability.id == AbilityId.EFFECT_CORROSIVEBILE:
                    continue
                if not self.can(AbilityId.EFFECT_CORROSIVEBILE, rav):
                    continue
                in_range = bile_targets.closer_than(9.0, rav)
                if not in_range:
                    continue
                # Spread biles over targets; stack them only when nothing else is in range.
                fresh = in_range.filter(lambda u: u.tag not in biled) or in_range
                pri = fresh.of_type(HIGH_VALUE_BILE_TYPES)
                chosen = pri.closest_to(rav) if pri else fresh.closest_to(rav)
                if plan.add(AbilityId.EFFECT_CORROSIVEBILE, (rav.tag,), target=chosen.position):
                    biled.add(chosen.tag)

        if plan.full:
            return

        # 3. Infestors: Fungal Growth on clumped enemies.
        infestors = self.units(UnitTypeId.INFESTOR).ready
        if infestors and enemies:
            fungaled: list[Point2] = []
            for inf in infestors:
                if plan.full:
                    break
                if inf.energy < 75 or not self.can(AbilityId.FUNGALGROWTH_FUNGALGROWTH, inf):
                    continue
                if self._busy_with(inf, SPELL_ABILITIES):
                    continue
                near = enemies.closer_than(10.0, inf).filter(
                    lambda u: not u.has_buff(BuffId.FUNGALGROWTH)
                    and all(u.distance_to(p) > 2.25 for p in fungaled)
                )
                if not near:
                    continue
                best = max(near, key=lambda c: near.closer_than(2.25, c).amount)
                if near.closer_than(2.25, best).amount >= 3:
                    if plan.add(AbilityId.FUNGALGROWTH_FUNGALGROWTH, (inf.tag,), target=best.position):
                        fungaled.append(best.position)

        if plan.full:
            return

        # 4. Vipers: Parasitic Bomb / Blinding Cloud / Abduct / Consume.
        vipers = self.units(UnitTypeId.VIPER).ready
        if vipers:
            abducted: set[int] = set()
            for v in vipers:
                if plan.full:
                    break
                if self._busy_with(v, SPELL_ABILITIES):
                    continue
                if v.energy >= 125 and air_enemies and self.can(AbilityId.PARASITICBOMB_PARASITICBOMB, v):
                    near_air = air_enemies.closer_than(8.5, v).filter(lambda u: u.tag in valid_tokens)
                    if near_air:
                        best_air = max(near_air, key=lambda c: near_air.closer_than(3.0, c).amount)
                        if near_air.closer_than(3.0, best_air).amount >= 2:
                            if plan.add(AbilityId.PARASITICBOMB_PARASITICBOMB, (v.tag,), target=best_air.tag):
                                continue
                if v.energy >= 100 and ground_enemies and self.can(AbilityId.BLINDINGCLOUD_BLINDINGCLOUD, v):
                    near_g = ground_enemies.closer_than(11.0, v)
                    if near_g:
                        best_g = max(near_g, key=lambda c: near_g.closer_than(2.2, c).amount)
                        if near_g.closer_than(2.2, best_g).amount >= 3:
                            if plan.add(AbilityId.BLINDINGCLOUD_BLINDINGCLOUD, (v.tag,), target=best_g.position):
                                continue
                if v.energy >= 75 and enemies and self.can(AbilityId.EFFECT_ABDUCT, v):
                    vip = enemies.closer_than(9.0, v).of_type(HIGH_VALUE_ABDUCT_TYPES).filter(
                        lambda u: u.tag in valid_tokens and u.tag not in abducted
                    )
                    if vip:
                        target_u = vip.closest_to(v)
                        if plan.add(AbilityId.EFFECT_ABDUCT, (v.tag,), target=target_u.tag):
                            abducted.add(target_u.tag)
                            continue
                if v.energy < 70 and not enemies.closer_than(16.0, v) and self.can(AbilityId.VIPERCONSUMESTRUCTURE_VIPERCONSUME, v):
                    food = self.structures.ready.filter(
                        lambda s: s.tag in valid_tokens and s.health >= 450 and s.distance_to(v) <= 12.0
                    )
                    if food:
                        if plan.add(AbilityId.VIPERCONSUMESTRUCTURE_VIPERCONSUME, (v.tag,), target=food.closest_to(v).tag):
                            continue

        if plan.full:
            return

        # 5. Morph 1 Overseer once Lair/Hive is ready and we have an army (or enemy has cloak).
        if self.structures.of_type({UnitTypeId.LAIR, UnitTypeId.HIVE}).ready:
            want_ovs = 2 if (self._enemy_has_air_or_cloak() or self._combat_supply() >= 48.0) else (1 if self._combat_supply() >= 24.0 else 0)
            overseers = self.units(UnitTypeId.OVERSEER).amount + int(self.already_pending(UnitTypeId.OVERSEER))
            if overseers < want_ovs:
                able_ovs = self.able(AbilityId.MORPH_OVERSEER, self.units(UnitTypeId.OVERLORD).idle)
                if able_ovs and plan.affordable_count(AbilityId.MORPH_OVERSEER, 1) > 0:
                    plan.add(AbilityId.MORPH_OVERSEER, (able_ovs[0],))

    def _ahead_enemies_and_power(self, army_center: Point2, front_pos: Point2, look_ahead: Point2) -> tuple[bool, float]:
        combat = [
            u for u in self._visible_enemy_combat_units()
            if u.distance_to(army_center) <= 24.0
            or u.distance_to(front_pos) <= 22.0
            or u.distance_to(look_ahead) <= 18.0
        ]
        defenses = [
            s for s in self.enemy_structures
            if s.is_ready
            and s.type_id in DEFENSIVE_STRUCTURE_TYPES
            and (
                s.distance_to(army_center) <= 24.0
                or s.distance_to(front_pos) <= 22.0
                or s.distance_to(look_ahead) <= 18.0
            )
        ]
        combined = combat + defenses
        return bool(combined), self._combat_power(combined)

    def _trigger_retreat(self, plan: StepPlan, mobile, supply: float, attack_supply: float, rally: Point2) -> None:
        self._attacking = False
        self._retreating = True
        self._retreat_moving = True
        self._staging_active = False
        self._retreat_start_step = self._step_count
        non_army = max(0.0, float(self.supply_used) - supply)
        max_cap = max(attack_supply, 194.0 - non_army)
        self._retreat_regrow_supply = min(max_cap, max(attack_supply, min(108.0, supply * 1.3)))
        to_retreat = [
            u for u in mobile
            if u.distance_to(rally) > 12.0 and not self._busy_with(u, SPELL_ABILITIES)
        ]
        tags = self.able(AbilityId.MOVE, to_retreat if to_retreat else mobile)
        if tags and plan.add(AbilityId.MOVE, tags, target=rally):
            self._last_rally_step = self._step_count

    def _manage_retreat(self, plan: StepPlan, mobile, rally: Point2) -> None:
        if self._step_count - self._last_rally_step < 8:
            return
        moving_back = [
            u for u in mobile
            if u.distance_to(rally) > 14.0
            and not self._busy_with(u, SPELL_ABILITIES)
            and (u.is_idle or u.is_attacking or not u.is_moving)
        ]
        tags = self.able(AbilityId.MOVE, moving_back)
        if tags and plan.add(AbilityId.MOVE, tags, target=rally):
            self._last_rally_step = self._step_count

    @staticmethod
    def _mean_pos(units: Iterable[Unit], fallback: Point2) -> Point2:
        pts = [u.position for u in units]
        if not pts:
            return fallback
        return Point2((sum(p.x for p in pts) / len(pts), sum(p.y for p in pts) / len(pts)))

    def _split_push_and_rear(self, mobile, target: Point2, rally: Point2) -> tuple[list[Unit], list[Unit], Point2]:
        ordered = sorted(mobile, key=lambda u: u.distance_to(target))
        lead_count = max(1, (len(ordered) + 1) // 2)
        front_center = self._mean_pos(ordered[:lead_count], ordered[0].position)
        rear = [
            u for u in ordered
            if front_center.distance_to(rally) > 26.0
            and u.distance_to(target) > 30.0
            and u.distance_to(front_center) > 26.0
            and (u.distance_to(rally) <= 24.0 or u.distance_to(rally) < u.distance_to(front_center))
        ]
        rear_tags = {u.tag for u in rear}
        main_force = [u for u in ordered if u.tag not in rear_tags]
        if not main_force:
            main_force = ordered
            rear = []
        return main_force, rear, self._mean_pos(main_force, front_center)

    def _manage_rear_reinforcements(self, plan: StepPlan, rear: list[Unit], main_center: Point2, rally: Point2) -> None:
        if not rear or plan.full:
            return
        far_idle = [
            u for u in rear
            if u.is_idle and u.distance_to(rally) > 14.0 and not self._busy_with(u, SPELL_ABILITIES)
        ]
        if far_idle and (len(far_idle) >= 3 or self._step_count - self._last_rally_step >= 14):
            tags = self.able(AbilityId.ATTACK, far_idle)
            if tags and plan.add(AbilityId.ATTACK, tags, target=rally):
                self._last_rally_step = self._step_count

        at_rally = [
            u for u in rear
            if u.distance_to(rally) <= 16.0 and not self._busy_with(u, SPELL_ABILITIES)
        ]
        reinf_supply = sum(SUPPLY_BY_TYPE.get(u.type_id, 1.0) for u in at_rally)
        ready_wave = len(at_rally) >= 8 or reinf_supply >= 12.0 or (self.supply_used >= 190 and len(at_rally) >= 4)
        if ready_wave and self._step_count - self._last_reinf_step >= 10:
            tags = self.able(AbilityId.ATTACK, at_rally)
            if tags and plan.add(AbilityId.ATTACK, tags, target=main_center):
                self._last_reinf_step = self._step_count

    def _manage_army(self, plan: StepPlan, attack_supply: float, keep_attack_supply: float) -> None:
        if plan.full:
            return
        army = self._combat_units()
        supply = self._combat_supply()
        threats = self._enemy_threats_near_base(28.0)

        # Desperate early rush defense: pull drones vs close mineral-line rushes (no splash/air), and recall when clear.
        close_worker_threats = (
            threats.filter(lambda e: any(e.distance_to(th) <= 9.5 for th in self.townhalls))
            if threats and self.townhalls
            else threats
        )
        no_pull_rush = {
            UnitTypeId.BANELING, UnitTypeId.HELLION, UnitTypeId.HELLIONTANK,
            UnitTypeId.ORACLE, UnitTypeId.BANSHEE, UnitTypeId.VOIDRAY, UnitTypeId.PHOENIX,
        }
        if (
            close_worker_threats
            and (supply < 6.0 or (self.time < 220 and supply < 8.0))
            and not threats.of_type(no_pull_rush)
            and close_worker_threats.amount <= 6
            and (close_worker_threats.amount >= 2 or self.units(UnitTypeId.QUEEN).ready.amount == 0)
        ):
            defenders = [
                w for w in self._mineral_workers()
                if self.can(AbilityId.ATTACK, w) and not w.is_attacking
            ]
            pull_n = min(len(defenders), close_worker_threats.amount * 3, 10)
            if pull_n > 0:
                plan.add(AbilityId.ATTACK, [w.tag for w in defenders[:pull_n]], target=close_worker_threats.first.position)
                if plan.full:
                    return
        elif self.workers and self.townhalls and self.context is not None and self.mineral_field:
            fighting_drones = [
                w for w in self.workers
                if w.is_attacking and self.can(AbilityId.HARVEST_GATHER, w)
                and (not close_worker_threats or close_worker_threats.of_type(no_pull_rush))
            ]
            if fighting_drones:
                valid_tokens = self.context.token_slot
                patches = [p for p in self.mineral_field if p.tag in valid_tokens]
                if patches:
                    th = self.townhalls.closest_to(fighting_drones[0])
                    patch = min(patches, key=lambda p: p.distance_to(th))
                    plan.add(AbilityId.HARVEST_GATHER, [w.tag for w in fighting_drones], target=patch.tag)

        # Pull Queens to defend close base threats (throttled to avoid per-step micro spam).
        if threats and self.townhalls and self._step_count - self._last_queen_def_step >= 6:
            close_threat = threats.filter(lambda e: any(e.distance_to(th) <= 22.0 for th in self.townhalls))
            if close_threat:
                q_range = 28.0 if self._enemy_power(close_threat) >= 6.0 else 18.0
                queens = [
                    q for q in self.units(UnitTypeId.QUEEN).ready
                    if self.can(AbilityId.ATTACK, q) and not q.is_attacking and q.distance_to(close_threat.closest_to(q)) <= q_range
                ]
                if queens and plan.add(AbilityId.ATTACK, [q.tag for q in queens], target=close_threat.first.position):
                    self._last_queen_def_step = self._step_count
                    if plan.full:
                        return

        if not army:
            self._attacking = False
            self._retreating = False
            self._retreat_moving = False
            self._retreat_regrow_supply = 0.0
            self._staging_active = False
            return

        rally = self._rally_point()
        mobile = army.filter(lambda u: u.type_id != UnitTypeId.LURKERMPBURROWED)

        # Unlock post-retreat lockout only after regrouping near home bases/rally and regrowing to target supply.
        if self._retreating:
            if mobile:
                ths = list(self.townhalls) if self.townhalls else []
                regrouped_n = sum(
                    1 for u in mobile
                    if u.distance_to(rally) <= 26.0
                    or any(u.distance_to(th.position) <= 20.0 for th in ths)
                )
                regrouped = regrouped_n >= max(1, math.ceil(len(mobile) * 0.70))
            else:
                regrouped = True
            min_elapsed = self._step_count - self._retreat_start_step >= 16
            if (regrouped and min_elapsed) or (self._step_count - self._retreat_start_step >= 75):
                self._retreat_moving = False
            regrown = supply >= self._retreat_regrow_supply
            if regrouped and regrown and min_elapsed:
                self._retreating = False
                self._retreat_moving = False
                self._retreat_regrow_supply = 0.0

        # Commit only if not locked out by retreat AND power beats remembered enemy army.
        if self._retreating:
            self._attacking = False
        else:
            our_power = self._combat_power(army)
            remembered_enemy = self._remembered_enemy_power()
            margin = 1.15 if self.supply_used < 194 else 1.0
            beats_enemy = remembered_enemy <= 0.0 or our_power >= remembered_enemy * margin
            if supply >= attack_supply and beats_enemy:
                self._attacking = True
            elif supply < keep_attack_supply:
                if self._attacking and mobile and any(u.distance_to(rally) > 18.0 for u in mobile):
                    in_base = bool(self.townhalls) and any(
                        u.distance_to(th.position) <= 24.0 for u in mobile for th in self.townhalls
                    )
                    if not in_base:
                        self._trigger_retreat(plan, mobile, supply, attack_supply, rally)
                self._attacking = False
                self._staging_active = False

        # A small raid can wipe a mineral line while the main army is away.
        # Divert nearby reinforcements, even those already attack-moving out.
        # Keep them out of the reinforcement wave until the raid clears.
        if self._attacking and threats and mobile:
            raiders = threats.filter(
                lambda e: e.type_id not in NON_COMBAT_ENEMY_TYPES
                and any(e.distance_to(th) <= 13 for th in self.townhalls)
            )
            if raiders and self._enemy_power(threats) <= supply * 0.45:
                raid = raiders.closest_to(rally)
                guards = mobile.filter(
                    lambda u: u.distance_to(raid) <= 25
                    and (not raid.is_flying or u.can_attack_air)
                    and not self._busy_with(u, SPELL_ABILITIES)
                )
                if guards:
                    if self._step_count % 8 == 0:
                        plan.add(AbilityId.ATTACK, (u.tag for u in guards), target=raid.position)
                    guard_tags = {u.tag for u in guards}
                    mobile = mobile.filter(lambda u: u.tag not in guard_tags)
                    if plan.full or not mobile:
                        return

        # Base defense overrides pushing when home is threatened and needed (keep burrowed lurkers out).
        if threats and mobile:
            threat_center = threats.center
            home_defenders = mobile.filter(
                lambda u: u.distance_to(rally) <= 40.0 or u.distance_to(threat_center) <= 35.0
            )
            if not self._attacking or self._enemy_power(threats) > supply * 0.45:
                pool = home_defenders if home_defenders else mobile
                can_aa = any(u.can_attack_air for u in pool)
                valid_threats = threats if can_aa else threats.filter(lambda u: not u.is_flying)
                if valid_threats:
                    target = valid_threats.closest_to(pool.center).position
                    idle_pool = [u for u in pool.idle if not self._busy_with(u, SPELL_ABILITIES)]
                    big_threat = len(valid_threats) >= 5
                    if not big_threat or len(idle_pool) >= 3 or self._step_count - self._last_attack_step >= 12:
                        to_send = self.able(AbilityId.ATTACK, idle_pool)
                    else:
                        to_send = []
                    if not to_send and self._step_count - self._last_attack_step >= 12:
                        non_atk = [u for u in pool if not u.is_attacking and not self._busy_with(u, SPELL_ABILITIES)]
                        to_send = self.able(AbilityId.ATTACK, non_atk)
                    if to_send and plan.add(AbilityId.ATTACK, to_send, target=target):
                        self._last_attack_step = self._step_count
                        return

        if self._retreating:
            if mobile and self._retreat_moving:
                self._manage_retreat(plan, mobile, rally)
            return

        if self._attacking:
            if not mobile:
                return
            probe_center = mobile.center
            has_aa = any(u.can_attack_air for u in mobile)
            target = self._select_attack_target(probe_center, has_aa)

            # Separate ground-only units if only flying enemy structures/units remain, and morph Mutas to finish floated buildings.
            ground_exists = self.enemy_units.filter(lambda u: not u.is_flying) or self.enemy_structures.filter(lambda s: not s.is_flying)
            if has_aa and not ground_exists:
                aa_units = mobile.filter(lambda u: u.can_attack_air)
                if aa_units:
                    mobile = aa_units
            if not ground_exists and any(s.is_flying for s in self.enemy_structures):
                spire_ready = self.structures.of_type({UnitTypeId.SPIRE, UnitTypeId.GREATERSPIRE}).ready
                if spire_ready and self.units(UnitTypeId.MUTALISK).amount + int(self.already_pending(UnitTypeId.MUTALISK)) < 6:
                    self._train_larva_unit(plan, AbilityId.LARVATRAIN_MUTALISK, max_count=4)

            main_force, rear, main_center = self._split_push_and_rear(mobile, target, rally)
            front_unit = min(main_force, key=lambda u: u.distance_to(target))
            dist_front_target = front_unit.distance_to(target)
            look_ahead = front_unit.position.towards(target, min(7.0, dist_front_target)) if dist_front_target > 1.0 else target

            # Check on approach and during combat with symmetric power scoring (no size cap).
            has_ahead, enemy_ahead_power = self._ahead_enemies_and_power(main_center, front_unit.position, look_ahead)
            in_base_defense = bool(self.townhalls) and any(
                front_unit.distance_to(th.position) <= 28.0 for th in self.townhalls
            )
            if has_ahead and not in_base_defense:
                local_ours = [
                    u for u in mobile
                    if u.distance_to(main_center) <= 28.0 or u.distance_to(front_unit.position) <= 26.0
                ]
                local_lurkers = [
                    u for u in army
                    if u.type_id == UnitTypeId.LURKERMPBURROWED
                    and (u.distance_to(main_center) <= 20.0 or u.distance_to(look_ahead) <= 18.0)
                ]
                local_power = self._combat_power(local_ours) + self._combat_power(local_lurkers)
                if local_power > 0.0 and enemy_ahead_power > local_power * 1.20:
                    self._trigger_retreat(plan, mobile, supply, attack_supply, rally)
                    return

            # Pre-engagement staging: stop at a staging point short of target until army is tight.
            close_contact = any(
                u.distance_to(main_center) <= 16.0 or u.distance_to(front_unit.position) <= 15.0
                for u in self._visible_enemy_combat_units()
            ) or main_center.distance_to(target) <= 16.0
            dists = sorted(u.distance_to(main_center) for u in main_force)
            tight_limit = max(10.0, min(19.0, 7.0 + math.sqrt(len(main_force)) * 1.4))
            p75_dist = dists[min(len(dists) - 1, int(0.75 * len(dists)))]
            front_gap = front_unit.distance_to(main_center)
            is_tight = len(main_force) <= 3 or (p75_dist <= tight_limit and front_gap <= tight_limit * 1.35)
            in_stage_zone = 15.0 < front_unit.distance_to(target) <= 32.0 and main_center.distance_to(target) > 16.0
            can_stage = self._staging_active or (self._step_count - self._last_stage_done_step >= 65)
            stage_timed_out = self._staging_active and (self._step_count - self._staging_start_step >= 45)

            if not close_contact and in_stage_zone and can_stage and not is_tight and not stage_timed_out:
                if not self._staging_active:
                    self._staging_active = True
                    self._staging_start_step = self._step_count
                if self._step_count - self._last_stage_step >= 8:
                    stage_dist = min(22.0, max(17.0, main_center.distance_to(target)))
                    stage_pt = target.towards(main_center, stage_dist)
                    to_stage = [
                        u for u in main_force
                        if not self._busy_with(u, SPELL_ABILITIES)
                        and (u.distance_to(stage_pt) > 5.0 or not u.is_idle)
                    ]
                    tags = self.able(AbilityId.ATTACK, to_stage)
                    if tags and plan.add(AbilityId.ATTACK, tags, target=stage_pt):
                        self._last_stage_step = self._step_count
            else:
                just_finished_staging = self._staging_active
                self._staging_active = False
                if just_finished_staging:
                    self._last_stage_done_step = self._step_count
                    all_tags = self.able(
                        AbilityId.ATTACK,
                        [u for u in main_force if not self._busy_with(u, SPELL_ABILITIES)],
                    )
                    if all_tags and plan.add(AbilityId.ATTACK, all_tags, target=target):
                        self._last_attack_step = self._step_count
                elif self._step_count - self._last_attack_step >= 6:
                    ready_main = [
                        u for u in main_force
                        if not self._busy_with(u, SPELL_ABILITIES)
                        and (u.is_idle or (not u.is_attacking and u.distance_to(target) > 14.0))
                    ]
                    in_target_zone = main_center.distance_to(target) <= 26.0
                    if ready_main and (
                        len(ready_main) >= 4
                        or (in_target_zone and (len(ready_main) >= 2 or self._step_count - self._last_attack_step >= 12))
                        or self._step_count - self._last_attack_step >= 32
                    ):
                        tags = self.able(AbilityId.ATTACK, ready_main)
                        if tags and plan.add(AbilityId.ATTACK, tags, target=target):
                            self._last_attack_step = self._step_count

            # Never send newly hatched rear units 1-by-1 across the map; rally & join in groups.
            self._manage_rear_reinforcements(plan, rear, main_center, rally)
        else:
            # Rally idle units to forward base staging area in groups.
            if self._step_count - self._last_rally_step >= 10:
                stragglers = [
                    u for u in mobile
                    if u.is_idle and u.distance_to(rally) > 8.0 and not self._busy_with(u, SPELL_ABILITIES)
                ]
                tags = self.able(AbilityId.ATTACK, stragglers)
                if tags and plan.add(AbilityId.ATTACK, tags, target=rally):
                    self._last_rally_step = self._step_count
