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

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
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
_SPREAD_ABILITIES = frozenset({
    AbilityId.BUILD_CREEPTUMOR, AbilityId.BUILD_CREEPTUMOR_TUMOR,
})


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
    own_structures = list(bot.structures)
    candidates = list(bot.units) + own_structures
    available: dict[int, frozenset[AbilityId]] = {}
    if candidates:
        answer = await bot.client.query_available_abilities_with_tag(candidates)
        available = {tag: frozenset(abilities) for tag, abilities in answer.items()}

    # Creep tumors that have spread already can do nothing more: no token for them.
    structures = [
        s for s in own_structures
        if s._proto.unit_type not in _CREEP_TUMOR_IDS or available.get(s.tag, frozenset()) & _SPREAD_ABILITIES
    ]
    tumors = [s for s in own_structures if s._proto.unit_type in _CREEP_TUMOR_IDS]
    enemy_structures = [s for s in bot.enemy_structures if s._proto.unit_type not in _CREEP_TUMOR_IDS]
    neutral = list(bot.mineral_field) + list(bot.vespene_geyser) + list(bot.destructables)

    bases = _base_positions(bot)
    groups = (
        (list(bot.units), _OWN_UNIT_PRIORITY, False),
        (structures, {**_OWN_STRUCTURE_PRIORITY, **{t: 1 for t in _CREEP_TUMOR_IDS}}, False),
        (list(bot.enemy_units), None, True),
        (enemy_structures, None, True),
        (neutral, None, True),
    )

    entities = np.zeros((N_TOKENS, N_TOKEN_FEATURES), dtype=np.float32)
    token_tags = np.zeros(N_TOKENS, dtype=np.uint64)
    densities = []
    offset = 0
    map_diag = math.hypot(grid.width, grid.height)
    for group, ((units, priority, nearest_first), slots) in enumerate(zip(groups, GROUP_SLOTS)):
        positions = _positions(units)
        if group < GROUP_NEUTRAL:
            densities.append(_density(positions, grid))
        chosen = _choose(units, positions, bases, slots, priority, nearest_first)
        for row, i in enumerate(chosen):
            unit = units[i]
            entities[offset + row] = _token(unit, positions[i], group, bases, grid, map_diag, index_map)
            token_tags[offset + row] = unit.tag
        offset += slots
    densities.append(_density(_positions(tumors), grid))

    spatial = np.stack([
        _static_height(bot, grid),
        _crop(bot.state.visibility.data_numpy.astype(np.float32) / 2.0, grid),
        _crop(bot.state.creep.data_numpy.astype(np.float32), grid),
        _crop(bot.game_info.pathing_grid.data_numpy.astype(np.float32), grid),
        *densities,
    ]).astype(np.float32)

    observation = Observation(spatial, _scalars(bot, enemy_structures), entities, token_tags)
    own_tags = token_tags[:N_OWN_TOKENS]
    context = StepContext(
        grid=grid,
        own_tags=own_tags,
        token_tags=token_tags,
        available=[
            available_indices(available.get(int(tag), ()), index_map) if tag else frozenset()
            for tag in own_tags
        ],
    )
    return observation, context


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


def _token(unit, position, group, bases, grid: MapGrid, map_diag: float, index_map) -> tuple[float, ...]:
    """One token row. Reads the protobuf directly: python-sc2's properties are slow."""
    p = unit._proto
    health_max, shield_max, energy_max = p.health_max, p.shield_max, p.energy_max
    dist = float(np.sqrt(((bases - position) ** 2).sum(-1)).min())
    order = index_map.get(p.orders[0].ability_id, 0) if p.orders else 0
    return (
        p.unit_type + 1,
        group,
        p.health / health_max if health_max > 0 else 0.0,
        p.shield / shield_max if shield_max > 0 else 0.0,
        p.energy / energy_max if energy_max > 0 else 0.0,
        min(max((position[0] - grid.x0) / grid.width, 0.0), 1.0),
        min(max((position[1] - grid.y0) / grid.height, 0.0), 1.0),
        float(p.is_flying),
        float(p.is_burrowed),
        p.build_progress,
        min(max(p.weapon_cooldown, 0.0), 32.0) / 32.0,
        float(p.display_type == _SNAPSHOT),
        min(dist / map_diag, 1.0),
        order,
        float(not p.orders),
        float(bool(_CARRY_BUFFS.intersection(p.buff_ids))),
        min(p.assigned_harvesters / 16.0, 2.0),
        min(p.ideal_harvesters / 16.0, 2.0),
    )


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
    """The playable area of a full-map [y, x] layer, resized to 64x64."""
    x0, y0 = int(grid.x0), int(grid.y0)
    x1, y1 = int(math.ceil(grid.x0 + grid.width)), int(math.ceil(grid.y0 + grid.height))
    area = np.ascontiguousarray(layer[y0:y1, x0:x1], dtype=np.float32)
    tensor = torch.from_numpy(area)[None, None]
    resized = F.interpolate(tensor, size=(SPATIAL_SIZE, SPATIAL_SIZE), mode="nearest")
    return resized[0, 0].numpy()


def _static_height(bot, grid: MapGrid) -> np.ndarray:
    """Terrain height never changes within a game: crop it once."""
    terrain = bot.game_info.terrain_height
    cached = getattr(bot, "_arch5_height_cache", None)
    if cached is None or cached[0] is not terrain:
        cached = (terrain, _crop(terrain.data_numpy.astype(np.float32) / 255.0, grid))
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
