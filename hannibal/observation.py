"""The arch5 observation: map image, scalars and entity tokens, plus the StepContext a
step's commands are checked against (hannibal/actions.py).

Differences from the arch4 observation in scaffold.py:
  - the map image covers the playable area only, the same area as the point grid,
    and has a ninth channel for our creep tumors;
  - five token groups, own tokens first: own units 200, own structures 48 (with the
    creep tumors that can still spread), enemy units 64, enemy structures 32, neutral
    (minerals, geysers, rocks) 32. Each token carries its unit's tag;
  - five more token features: current order, idle, carrying resources, assigned and
    ideal harvesters;
  - the scalars add Zerg upgrades.

observe() makes one query a step for the abilities of every own unit and structure. The
answer is both the action mask and the per-unit selection mask.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from s2clientprotocol import query_pb2 as query_pb
from sc2.constants import IS_CARRYING_RESOURCES
from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId

from hannibal.actions import MapGrid, StepContext, available_indices
from hannibal.scaffold import (
    _CREEP_TUMOR_IDS,
    _OWN_STRUCTURE_PRIORITY,
    _OWN_UNIT_PRIORITY,
    _SNAPSHOT,
    GAME_TIME_NORM,
    INCOME_NORM,
    nearest_cells,
)

OWN_UNIT_SLOTS = 200
OWN_STRUCTURE_SLOTS = 48
ENEMY_UNIT_SLOTS = 64
ENEMY_STRUCTURE_SLOTS = 32
NEUTRAL_SLOTS = 32
GROUP_SLOTS = (OWN_UNIT_SLOTS, OWN_STRUCTURE_SLOTS, ENEMY_UNIT_SLOTS, ENEMY_STRUCTURE_SLOTS, NEUTRAL_SLOTS)
GROUP_OWN_UNIT, GROUP_OWN_STRUCTURE, GROUP_ENEMY_UNIT, GROUP_ENEMY_STRUCTURE, GROUP_NEUTRAL = range(5)
N_GROUPS = len(GROUP_SLOTS)
N_OWN_TOKENS = OWN_UNIT_SLOTS + OWN_STRUCTURE_SLOTS
N_TOKENS = sum(GROUP_SLOTS)

# Token columns
#   0 type index (UnitTypeId value + 1; 0 = empty slot)   1 group
#   2 health  3 shield  4 energy  5 x  6 y (both over the playable area)
#   7 flying  8 burrowed  9 build progress  10 weapon cooldown  11 snapshot
#   12 distance to our nearest base  13 current order (ABILITIES index, 0 none)
#   14 idle  15 carrying resources  16 assigned harvesters  17 ideal harvesters
N_TOKEN_FEATURES = 18
TOKEN_ORDER_COLUMN = 13

# Map channels: 0 terrain height, 1 visibility, 2 creep, 3 pathing, then the log count
# per cell of 4 own units, 5 own structures, 6 enemy units, 7 enemy structures,
# 8 own creep tumors.
N_SPATIAL_CHANNELS = 9
SPATIAL_SIZE = 64

_UPGRADE_LINES = (
    (UpgradeId.ZERGMELEEWEAPONSLEVEL1, UpgradeId.ZERGMELEEWEAPONSLEVEL2, UpgradeId.ZERGMELEEWEAPONSLEVEL3),
    (UpgradeId.ZERGMISSILEWEAPONSLEVEL1, UpgradeId.ZERGMISSILEWEAPONSLEVEL2, UpgradeId.ZERGMISSILEWEAPONSLEVEL3),
    (UpgradeId.ZERGGROUNDARMORSLEVEL1, UpgradeId.ZERGGROUNDARMORSLEVEL2, UpgradeId.ZERGGROUNDARMORSLEVEL3),
    (UpgradeId.ZERGFLYERWEAPONSLEVEL1, UpgradeId.ZERGFLYERWEAPONSLEVEL2, UpgradeId.ZERGFLYERWEAPONSLEVEL3),
    (UpgradeId.ZERGFLYERARMORSLEVEL1, UpgradeId.ZERGFLYERARMORSLEVEL2, UpgradeId.ZERGFLYERARMORSLEVEL3),
)
_UPGRADES = (
    UpgradeId.ZERGLINGMOVEMENTSPEED, UpgradeId.ZERGLINGATTACKSPEED, UpgradeId.BURROW,
    UpgradeId.OVERLORDSPEED, UpgradeId.GLIALRECONSTITUTION, UpgradeId.TUNNELINGCLAWS,
    UpgradeId.CENTRIFICALHOOKS, UpgradeId.EVOLVEGROOVEDSPINES, UpgradeId.EVOLVEMUSCULARAUGMENTS,
    UpgradeId.FRENZY, UpgradeId.LURKERRANGE, UpgradeId.DIGGINGCLAWS, UpgradeId.NEURALPARASITE,
    UpgradeId.ANABOLICSYNTHESIS, UpgradeId.CHITINOUSPLATING,
)
N_SCALARS = 16 + len(_UPGRADE_LINES) + len(_UPGRADES)

_CARRY_BUFFS = frozenset(b.value for b in IS_CARRYING_RESOURCES)
_ARMY_TYPES = frozenset({
    UnitTypeId.ZERGLING, UnitTypeId.BANELING, UnitTypeId.HYDRALISK, UnitTypeId.MUTALISK,
    UnitTypeId.ROACH, UnitTypeId.CORRUPTOR, UnitTypeId.BROODLORD, UnitTypeId.ULTRALISK,
    UnitTypeId.INFESTOR, UnitTypeId.LURKERMP, UnitTypeId.RAVAGER, UnitTypeId.SWARMHOSTMP,
    UnitTypeId.VIPER,
})
_SPREAD_ABILITIES = frozenset({AbilityId.BUILD_CREEPTUMOR.value, AbilityId.BUILD_CREEPTUMOR_TUMOR.value})


@dataclass
class Observation:
    spatial: np.ndarray      # (N_SPATIAL_CHANNELS, SPATIAL_SIZE, SPATIAL_SIZE) float32 in [0, 1]
    scalars: np.ndarray      # (N_SCALARS,) float32
    entities: np.ndarray     # (N_TOKENS, N_TOKEN_FEATURES) float32
    token_tags: np.ndarray   # (N_TOKENS,) uint64, 0 = empty slot


async def observe(bot, grid: MapGrid, index_map: dict[int, int]) -> tuple[Observation, StepContext]:
    """The observation of the current frame and the context its commands are checked
    against. `bot` is a Scaffold (it keeps the income average); index_map comes from
    actions.generic_index_map."""
    own_units, own_structures = list(bot.units), list(bot.structures)
    asked = asyncio.ensure_future(_abilities(bot.client, own_units + own_structures, index_map))
    try:
        await asyncio.sleep(0)      # the question goes out; the game answers while this builds the rest
        tumors = [s for s in own_structures if s._proto.unit_type in _CREEP_TUMOR_IDS]
        enemy_structures = [s for s in bot.enemy_structures if s._proto.unit_type not in _CREEP_TUMOR_IDS]
        neutral = list(bot.mineral_field) + list(bot.vespene_geyser) + list(bot.destructables)
        bases = _base_positions(bot)
        entities = np.zeros((N_TOKENS, N_TOKEN_FEATURES), dtype=np.float32)
        token_tags = np.zeros(N_TOKENS, dtype=np.uint64)

        def fill(group: int, units: list[Any], priority: dict[int, int] | None, nearest_first: bool) -> np.ndarray:
            """Put a group's units into its slots. Returns all their positions."""
            positions = _positions(units)
            chosen = _choose(units, positions, bases, GROUP_SLOTS[group], priority, nearest_first)
            if chosen:
                offset = sum(GROUP_SLOTS[:group])
                part = [units[i] for i in chosen]
                entities[offset:offset + len(part)] = _tokens(part, positions[chosen], group, bases, grid, index_map)
                token_tags[offset:offset + len(part)] = [u._proto.tag for u in part]
            return positions

        units_at = fill(0, own_units, _OWN_UNIT_PRIORITY, False)
        enemies_at = fill(2, list(bot.enemy_units), None, True)
        enemy_structures_at = fill(3, enemy_structures, None, True)
        fill(GROUP_NEUTRAL, neutral, None, True)
        layers = [
            _static_height(bot, grid),
            _crop(bot.state.visibility.data_numpy, grid) / 2.0,
            _crop(bot.state.creep.data_numpy, grid),
            _crop(bot.game_info.pathing_grid.data_numpy, grid),
        ]
        scalars = _scalars(bot, enemy_structures)
        available, can_spread = await asked
    except BaseException:
        asked.cancel()
        raise

    # Creep tumors that have spread already can do nothing more: no token for them.
    structures = [s for s in own_structures if s._proto.unit_type not in _CREEP_TUMOR_IDS or s._proto.tag in can_spread]
    structures_at = fill(1, structures, {**_OWN_STRUCTURE_PRIORITY, **{t: 1 for t in _CREEP_TUMOR_IDS}}, False)
    spatial = np.stack(layers + [_density(at, grid) for at in (units_at, structures_at, enemies_at, enemy_structures_at,
                                                               _positions(tumors))]).astype(np.float32)

    observation = Observation(spatial, scalars, entities, token_tags)
    own_tags = token_tags[:N_OWN_TOKENS]
    nothing: frozenset[int] = frozenset()
    context = StepContext(
        grid=grid,
        own_tags=own_tags,
        token_tags=token_tags,
        available=[available.get(tag, nothing) for tag in own_tags.tolist()],
    )
    return observation, context


async def _abilities(client, units: list[Any], index_map: Mapping[int, int]) -> tuple[dict[int, frozenset[int]], set[int]]:
    """What each unit can do now, as ABILITIES indices by tag, and the tags of the creep
    tumors that can still spread."""
    if not units:
        return {}, set()
    answer = await client._execute(query=query_pb.RequestQuery(  # pyright: ignore[reportAttributeAccessIssue]
        abilities=[query_pb.RequestQueryAvailableAbilities(unit_tag=u._proto.tag) for u in units]))  # pyright: ignore[reportAttributeAccessIssue]
    # Units of a kind mostly have the same list: translate each list once.
    known: dict[tuple[int, ...], tuple[frozenset[int], bool]] = {}
    available, can_spread = {}, set()
    for unit in answer.query.abilities:
        ids = tuple([a.ability_id for a in unit.abilities])
        if ids not in known:
            known[ids] = (available_indices(ids, index_map), not _SPREAD_ABILITIES.isdisjoint(ids))
        available[unit.unit_tag], spreads = known[ids]
        if spreads:
            can_spread.add(unit.unit_tag)
    return available, can_spread


def _base_positions(bot) -> np.ndarray:
    if bot.townhalls:
        return np.array([(t._proto.pos.x, t._proto.pos.y) for t in bot.townhalls], dtype=np.float32)
    return np.array([tuple(bot.start_location)], dtype=np.float32)


def _positions(units) -> np.ndarray:
    if not units:
        return np.zeros((0, 2), dtype=np.float32)
    return np.array([(u._proto.pos.x, u._proto.pos.y) for u in units], dtype=np.float32)


def _choose(units, positions, bases, slots, priority, nearest_first) -> list[int]:
    """Indices of the units that get a token, most relevant first."""
    if not units:
        return []
    order = list(range(len(units)))
    if nearest_first:
        dist = np.sqrt(((positions[:, None, :] - bases[None, :, :]) ** 2).sum(-1)).min(axis=1)
        order = list(np.argsort(dist, kind="stable"))
    elif priority:
        order.sort(key=lambda i: priority.get(units[i]._proto.unit_type, 0))
    return [int(i) for i in order[:slots]]


def _tokens(units: list[Any], positions: np.ndarray, group: int, bases: np.ndarray, grid: MapGrid,
            index_map: Mapping[int, int]) -> np.ndarray:
    """A token row per unit. Reads the protobuf directly: python-sc2's properties are slow."""
    rows = []
    for unit in units:
        p = unit._proto
        health_max, shield_max, energy_max, orders, buffs = p.health_max, p.shield_max, p.energy_max, p.orders, p.buff_ids
        rows.append((
            p.unit_type + 1,
            group,
            p.health / health_max if health_max > 0 else 0.0,
            p.shield / shield_max if shield_max > 0 else 0.0,
            p.energy / energy_max if energy_max > 0 else 0.0,
            0.0, 0.0,                   # the position, below
            p.is_flying,
            p.is_burrowed,
            p.build_progress,
            p.weapon_cooldown,
            p.display_type == _SNAPSHOT,
            0.0,                        # the distance to the nearest base, below
            index_map.get(orders[0].ability_id, 0) if orders else 0,
            not orders,
            bool(buffs) and not _CARRY_BUFFS.isdisjoint(buffs),
            p.assigned_harvesters,
            p.ideal_harvesters,
        ))
    out = np.array(rows, dtype=np.float32)
    out[:, 5] = np.clip((positions[:, 0] - grid.x0) / grid.width, 0.0, 1.0)
    out[:, 6] = np.clip((positions[:, 1] - grid.y0) / grid.height, 0.0, 1.0)
    out[:, 10] = np.clip(out[:, 10], 0.0, 32.0) / 32.0
    nearest = np.sqrt(((positions[:, None] - bases[None]) ** 2).sum(-1)).min(1)
    out[:, 12] = np.minimum(nearest.astype(np.float64) / math.hypot(grid.width, grid.height), 1.0)
    out[:, 16:18] = np.minimum(out[:, 16:18] / 16.0, 2.0)
    return out


def _density(positions: np.ndarray, grid: MapGrid) -> np.ndarray:
    """Log count of units per cell of the 64x64 grid, [y, x]."""
    size = SPATIAL_SIZE
    counts = np.zeros(size * size, dtype=np.float32)
    if len(positions):
        cols = np.clip(((positions[:, 0] - grid.x0) / grid.width * size).astype(np.int64), 0, size - 1)
        rows = np.clip(((positions[:, 1] - grid.y0) / grid.height * size).astype(np.int64), 0, size - 1)
        np.add.at(counts, rows * size + cols, 1.0)
    return np.minimum(np.log1p(counts) / math.log1p(16.0), 1.0).reshape(size, size)


def _crop(layer: np.ndarray, grid: MapGrid) -> np.ndarray:
    """The playable area of a full-map [y, x] layer, resized to 64x64 (nearest cell)."""
    rows, cols = _crop_cells(layer.shape, grid.x0, grid.y0, grid.width, grid.height)
    return layer[rows, cols].astype(np.float32)


@lru_cache(maxsize=16)
def _crop_cells(shape: tuple[int, int], x0: float, y0: float, width: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    top, left = min(int(math.ceil(y0 + height)), shape[0]), min(int(math.ceil(x0 + width)), shape[1])
    rows = int(y0) + nearest_cells(top - int(y0), SPATIAL_SIZE)
    cols = int(x0) + nearest_cells(left - int(x0), SPATIAL_SIZE)
    return rows[:, None], cols[None]


def _static_height(bot, grid: MapGrid) -> np.ndarray:
    """Terrain height never changes within a game: crop it once."""
    terrain = bot.game_info.terrain_height
    cached = getattr(bot, "_arch5_height_cache", None)
    if cached is None or cached[0] is not terrain:
        cached = (terrain, _crop(terrain.data_numpy, grid) / 255.0)
        bot._arch5_height_cache = cached
    return cached[1]


def _scalars(bot, enemy_structures) -> np.ndarray:
    upgrades = bot.state.upgrades
    enemy_race = bot.enemy_race
    base = [
        min(bot.vespene / 1000.0, 1.0),
        min(bot.minerals / 1500.0, 1.0),
        bot.supply_used / 200.0,
        bot.supply_cap / 200.0,
        min(bot.time / GAME_TIME_NORM, 1.0),
        bot.units(UnitTypeId.DRONE).amount / 50.0,
        bot.units.of_type(_ARMY_TYPES).amount / 100.0,
        min(bot.larva.amount / 20.0, 1.0),
        min(bot._update_income_ema() / INCOME_NORM, 2.0),
        bot.supply_army / 200.0,
        bot.townhalls.amount / 6.0,
        min(len(bot.enemy_units) / 50.0, 2.0),
        min(len(enemy_structures) / 30.0, 2.0),
        float(enemy_race == Race.Terran),
        float(enemy_race == Race.Zerg),
        float(enemy_race == Race.Protoss),
    ]
    levels = [sum(u in upgrades for u in line) / 3.0 for line in _UPGRADE_LINES]
    flags = [float(u in upgrades) for u in _UPGRADES]
    return np.array(base + levels + flags, dtype=np.float32)
