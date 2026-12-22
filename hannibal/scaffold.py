"""Scaffold, the game interface StarAgent plays through: it builds the observation
(map image, resource vector, entity tokens), defines the action space and which
actions are legal each step, carries out the chosen action with its parameters, and
computes the shaped reward and the performance metrics of a game."""

import math
from collections.abc import Iterable

import numpy as np
from sc2.bot_ai import BotAI
from sc2.data import DisplayType, Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

# ---------------------------------------------------------------------------
# ACTION SPACE  (47 actions; architecture 3 gave every unit its own action)
#
# Design principles vs original:
#   1. NO redundant overlaps – economy management, worker assignment, and
#      overlord production are unified into single macro actions.
#   2. EXPLICIT unit production – the model picks the exact unit type.
#      train_zergling and train_baneling are separate so the model can
#      independently decide to mass lings vs convert them to banes.
#   3. RESEARCH covers all upgrade tiers, bundled per tech building.
#   4. SCOUT action exposed (the method already existed but had no action).
#   5. NYDUS / OVERSEER / CHANGELING absorbed into a single "specialist"
#      action rather than burning 4 slots for rarely-used niche moves.
#   6. DEFEND / ATTACK separated into "rally-defend", "attack-push", and
#      "harass-economy" – clear intent with distinct reward signals.
#   7. Action indices are STABLE: new actions are appended, not inserted,
#      so saved checkpoints remain forward-compatible.
#
# Index → intent
#  0  no_op
#  --- ECONOMY ---
#  1  manage_economy          (train drones + return idle workers to minerals)
#  2  saturate_gas            (build extractors + fill them to ideal)
#  3  ensure_supply           (train overlords until cap ≥ used+8)
#  4  expand                  (build hatchery at next free expansion)
#  5  train_queen             (one queen per idle hatchery with pool ready)
#  6  inject_larva            (queens inject all hatcheries with ≥25 energy)
#  7  spread_creep            (spare queens drop creep tumors; inject takes priority)
#  8  transfuse               (queens heal injured units)
#  --- T1 STRUCTURES ---
#  9  build_spawning_pool
# 10  build_roach_warren
# 11  build_baneling_nest
# 12  build_evolution_chamber
# 13  build_spine_crawler
# 14  build_spore_crawler
#  --- T2 STRUCTURES (require Lair) ---
# 15  morph_to_lair
# 16  build_hydralisk_den
# 17  build_spire
# 18  build_lurker_den
# 19  build_infestation_pit
#  --- T3 STRUCTURES (require Hive) ---
# 20  morph_to_hive
# 21  build_greater_spire
# 22  build_ultralisk_cavern
#  --- UNIT PRODUCTION ---
# 23  train_zergling          (mass zerglings from larva)
# 24  train_roach
# 25  train_mutalisk
# 26  train_hydralisk
# 27  train_lurker            (morphs hydras → lurkers)
# 28  train_ultralisk
#  --- UPGRADES (bundled per building) ---
# 29  research_pool_upgrades  (ling speed)
# 30  research_warren_upgrades (roach speed, then burrow)
# 31  research_evo_upgrades   (ground armor L1-L3, then melee L1-L3)
# 32  research_air_upgrades   (flyer attacks, air armor, hydra range+speed)
# 33  research_special        (neural parasite, baneling speed)
#  --- MILITARY ---
# 34  attack_push             (attack-move toward enemy base/units)
# 35  defend_base             (attack nearby threats near our base)
# 36  harass_economy          (zerglings/mutalisks hit enemy workers/minerals)
# 37  scout                   (idle zerglings/overlords explore expansions)
#  --- SPECIALIST ---
# 38  build_overseer          (morph idle overlord → overseer for detection)
#  --- T1 UNIT (appended for stability) ---
# 39  train_baneling          (morph zerglings → banelings)
# 40  retreat_to_location
#  --- ONE ACTION PER UNIT (architecture 3) ---
# 41  train_corruptor
# 42  train_brood_lord        (morphs corruptors → brood lords)
# 43  train_infestor
# 44  train_ravager           (morphs roaches → ravagers)
# 45  train_swarm_host
# 46  train_viper
# Spells are scripted, like the rest of the micro: see Scaffold.cast_spells.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# ACTION PARAMETER SPECIFICATION
#
# Each action can take up to N_ACTION_PARAMS continuous parameters in [0, 1].
# The model outputs these via a sigmoid ParameterHead (networks.py).
#
# param[0] = "quantity"   – how many units/structures to train/build (scaled per action)
# param[1] = "aggression" – for military actions: how aggressively to commit
# param[2] = "target_x"   – attack/retreat position x (normalized 0-1), from the target pointer
# param[3] = "target_y"   – attack/retreat position y (normalized 0-1), from the target pointer
# param[4] = "retreat_x"  – unused
# param[5] = "retreat_y"  – unused
# The policy outputs param[0:2] from a Gaussian head; param[2:4] is the position of
# the entity the target pointer chose (0, 0 = no target: scripted default).
#
# Actions with no parameters still receive the param vector; they ignore it.
# The mapping below documents which param index is meaningful per action.
#
# Index → (param_index, semantic, lo, hi)
#   lo/hi: the raw integer range that param[0] in [0,1] maps to.
# ---------------------------------------------------------------------------
N_ACTION_PARAMS = 6  # [quantity, aggression, target_x, target_y, retreat_x, retreat_y]

# For each action: tuple of (quantity_lo, quantity_hi) — aggression is always [0,1]
ACTION_IDS = {
    "no_op": 0,
    "manage_economy": 1,
    "saturate_gas": 2,
    "ensure_supply": 3,
    "expand": 4,
    "train_queen": 5,
    "inject_larva": 6,
    "spread_creep": 7,
    "transfuse": 8,
    "build_spawning_pool": 9,
    "build_roach_warren": 10,
    "build_baneling_nest": 11,
    "build_evolution_chamber": 12,
    "build_spine_crawler": 13,
    "build_spore_crawler": 14,
    "morph_to_lair": 15,
    "build_hydralisk_den": 16,
    "build_spire": 17,
    "build_lurker_den": 18,
    "build_infestation_pit": 19,
    "morph_to_hive": 20,
    "build_greater_spire": 21,
    "build_ultralisk_cavern": 22,
    "train_zergling": 23,
    "train_roach": 24,
    "train_mutalisk": 25,
    "train_hydralisk": 26,
    "train_lurker": 27,
    "train_ultralisk": 28,
    "research_pool_upgrades": 29,
    "research_warren_upgrades": 30,
    "research_evo_upgrades": 31,
    "research_air_upgrades": 32,
    "research_special": 33,
    "attack_push": 34,
    "defend_base": 35,
    "harass_economy": 36,
    "scout": 37,
    "build_overseer": 38,
    "train_baneling": 39,
    "retreat_to_location": 40,
    "train_corruptor": 41,
    "train_brood_lord": 42,
    "train_infestor": 43,
    "train_ravager": 44,
    "train_swarm_host": 45,
    "train_viper": 46,
}

ACTION_NAMES = {idx: name for name, idx in ACTION_IDS.items()}

# ---------------------------------------------------------------------------
# ACTION TYPE FACTORIZATION
#
# Actions are grouped into high-level categories. The policy first chooses an
# action type, then a specific action within that type. This makes the action
# space more structured and sample-efficient.
# ---------------------------------------------------------------------------
ACTION_TYPE_NAMES = [
    "macro",
    "production",
    "combat",
    "tech",
]
ACTION_TYPE_IDS = {name: idx for idx, name in enumerate(ACTION_TYPE_NAMES)}

ACTIONS_BY_TYPE = {
    ACTION_TYPE_IDS["macro"]: [
        0,  # no_op
        1,  # manage_economy
        2,  # saturate_gas
        3,  # ensure_supply
        4,  # expand
        5,  # train_queen
        6,  # inject_larva
        7,  # spread_creep
        8,  # transfuse
    ],
    ACTION_TYPE_IDS["production"]: [
        23,  # train_zergling
        24,  # train_roach
        25,  # train_mutalisk
        26,  # train_hydralisk
        27,  # train_lurker
        28,  # train_ultralisk
        38,  # build_overseer
        39,  # train_baneling
        41,  # train_corruptor
        42,  # train_brood_lord
        43,  # train_infestor
        44,  # train_ravager
        45,  # train_swarm_host
        46,  # train_viper
    ],
    ACTION_TYPE_IDS["combat"]: [
        34,  # attack_push
        35,  # defend_base
        36,  # harass_economy
        37,  # scout
        40,  # retreat_to_location
    ],
    ACTION_TYPE_IDS["tech"]: [
        9,   # build_spawning_pool
        10,  # build_roach_warren
        11,  # build_baneling_nest
        12,  # build_evolution_chamber
        13,  # build_spine_crawler
        14,  # build_spore_crawler
        15,  # morph_to_lair
        16,  # build_hydralisk_den
        17,  # build_spire
        18,  # build_lurker_den
        19,  # build_infestation_pit
        20,  # morph_to_hive
        21,  # build_greater_spire
        22,  # build_ultralisk_cavern
        29,  # research_pool_upgrades
        30,  # research_warren_upgrades
        31,  # research_evo_upgrades
        32,  # research_air_upgrades
        33,  # research_special
    ],
}

ACTION_TYPE_FOR_ACTION = {}
ACTION_LOCAL_INDEX = {}
for type_id, actions in ACTIONS_BY_TYPE.items():
    for local_idx, action_idx in enumerate(actions):
        ACTION_TYPE_FOR_ACTION[action_idx] = type_id
        ACTION_LOCAL_INDEX[action_idx] = local_idx

if len(ACTION_TYPE_FOR_ACTION) != len(ACTION_NAMES):
    missing = sorted(set(ACTION_NAMES.keys()) - set(ACTION_TYPE_FOR_ACTION.keys()))
    raise AssertionError(f"Action type map incomplete; missing: {missing}")


ACTION_PARAM_RANGES = {
    # economy
    1:  (1, 6),   # manage_economy: max_orders 1-6
    2:  (1, 3),   # saturate_gas: (unused qty, kept for uniform interface)
    3:  (1, 4),   # ensure_supply: max_overlords 1-4
    5:  (1, 3),   # train_queen: n 1-3
    # unit production
    23: (1, 6),   # train_zergling: n 1-6
    24: (1, 5),   # train_roach: n 1-5
    25: (1, 4),   # train_mutalisk: n 1-4
    26: (1, 5),   # train_hydralisk: n 1-5
    27: (1, 3),   # train_lurker: n 1-3
    28: (1, 3),   # train_ultralisk: n 1-3
    41: (1, 4),   # train_corruptor: n 1-4
    42: (1, 3),   # train_brood_lord: n 1-3
    43: (1, 3),   # train_infestor: n 1-3
    44: (1, 4),   # train_ravager: n 1-4
    45: (1, 3),   # train_swarm_host: n 1-3
    46: (1, 2),   # train_viper: n 1-2
    39: (1, 4),   # train_baneling: n 1-4``
    # military – param[1] = aggression controls force-commitment threshold
    34: (1, 1),   # attack_push: aggression only
    35: (1, 1),   # defend_base: aggression only
    36: (1, 8),   # harass_economy: max_units 1-8
}

# Actions whose param[2:4] is a map position chosen by the target pointer.
ATTACK_TARGET_ACTIONS = frozenset({ACTION_IDS["attack_push"]})           # an enemy unit or structure
RETREAT_TARGET_ACTIONS = frozenset({ACTION_IDS["retreat_to_location"]})  # one of our structures


# ---------------------------------------------------------------------------
# OBSERVATION SPEC
#
# spatial:   N_SPATIAL_CHANNELS x SPATIAL_SIZE x SPATIAL_SIZE
#   0 terrain height, 1 visibility, 2 creep, 3 pathing,
#   4-7 unit density (log count per cell): own units, enemy units,
#       own structures, enemy structures
# resources: N_RESOURCE_FEATURES scalars, roughly in [0, 1] (see get_observation)
# entities:  MAX_ENTITIES x N_ENTITY_FEATURES, one fixed slot range per group,
#            unused slots are zero rows (type index 0 = padding):
#   0 type index (UnitTypeId value + 1)   1 group (ENTITY_GROUP_*)
#   2 health  3 shield  4 energy  5 x  6 y  7 flying  8 burrowed
#   9 build progress  10 weapon cooldown  11 snapshot (remembered, not visible)
#   12 distance to our nearest base
# ---------------------------------------------------------------------------
ENTITY_GROUP_OWN_UNIT = 0
ENTITY_GROUP_ENEMY_UNIT = 1
ENTITY_GROUP_OWN_STRUCTURE = 2
ENTITY_GROUP_ENEMY_STRUCTURE = 3
ENTITY_BUDGETS = (64, 32, 24, 24)        # token slots per group, in group order
N_ENTITY_FEATURES = 13
ENTITY_X_COLUMN = 5
ENTITY_Y_COLUMN = 6
N_UNIT_TYPES = max(t.value for t in UnitTypeId) + 2   # +1 for the padding index 0
N_SPATIAL_CHANNELS = 8
SPATIAL_SIZE = 64
N_RESOURCE_FEATURES = 16
INCOME_EMA_SECONDS = 10.0
# The observation's game clock reaches 1 at AI Arena's game length: its arena client ends
# a game as a tie after 60486 game loops, 45 minutes.
GAME_TIME_NORM = 45 * 60.0
INCOME_NORM = 50.0          # minerals per game second; about three saturated bases

# Caps of the reward potential's terms (Scaffold._potential_terms): a term grows to 1 at
# its cap and stays there.
WORKER_CAP = 66.0           # working drones: three bases with 16 on minerals, 6 on gas
TOWNHALL_CAP = 4.0
ARMY_VALUE_CAP = 8000.0     # resources in army units (eggs and morphs included) and upgrades
BANK_CAP = 1500.0           # unspent minerals plus gas at which the spending term reaches 0
THREAT_CAP = 20.0           # enemy combat units near any of our townhalls
# Spells (Scaffold.cast_spells): energy costs, ranges and radii from the game, and the
# cooldowns this code keeps itself, in game seconds.
BILE_RANGE = 9.0
BILE_COOLDOWN = 7.0
FUNGAL_ENERGY = 75
FUNGAL_RANGE = 10.0
FUNGAL_RADIUS = 2.25
LOCUST_REACH = 25.0             # locusts walk to their target and live 18 s
LOCUST_COOLDOWN = 43.0
PARASITIC_BOMB_ENERGY = 125
PARASITIC_BOMB_RANGE = 8.0
PARASITIC_BOMB_RADIUS = 3.0
BLINDING_CLOUD_ENERGY = 100
BLINDING_CLOUD_RANGE = 11.0
BLINDING_CLOUD_RADIUS = 2.0
CONSUME_BELOW_ENERGY = 50       # Consume gives 50 energy for 200 of a structure's life
CONSUME_MIN_HEALTH = 400
CONSUME_COOLDOWN = 15.0
# The trade reward of a step (Scaffold._trade_reward): the resources destroyed minus those
# lost in the step, over TRADE_SCALE, clipped to +-TRADE_STEP_CLIP. Workers and townhalls
# (the score's economy category) count ECONOMY_KILL_BONUS extra when we destroy them.
TRADE_SCALE = 2000.0
TRADE_STEP_CLIP = 1.0
ECONOMY_KILL_BONUS = 0.5

# Enemy units that are no threat to a base: base_safety counts only the others.
_NON_THREATS = frozenset({
    UnitTypeId.SCV, UnitTypeId.PROBE, UnitTypeId.DRONE, UnitTypeId.MULE,
    UnitTypeId.OVERLORD, UnitTypeId.OVERLORDTRANSPORT, UnitTypeId.OVERSEER,
    UnitTypeId.OVERSEERSIEGEMODE, UnitTypeId.OBSERVER, UnitTypeId.OBSERVERSIEGEMODE,
    UnitTypeId.CHANGELING, UnitTypeId.CHANGELINGMARINE, UnitTypeId.CHANGELINGMARINESHIELD,
    UnitTypeId.CHANGELINGZEALOT, UnitTypeId.CHANGELINGZERGLING,
    UnitTypeId.CHANGELINGZERGLINGWINGS, UnitTypeId.LARVA, UnitTypeId.EGG,
    UnitTypeId.BROODLING, UnitTypeId.LOCUSTMP, UnitTypeId.LOCUSTMPFLYING,
})
_SCORE_CATEGORIES = ("none", "army", "economy", "technology", "upgrade")

_SNAPSHOT = DisplayType.Snapshot.value
_CREEP_TUMOR_IDS = frozenset(t.value for t in (
    UnitTypeId.CREEPTUMOR, UnitTypeId.CREEPTUMORBURROWED,
    UnitTypeId.CREEPTUMORQUEEN, UnitTypeId.CREEPTUMORMISSILE,
))
# Lower = kept first when a group has more units than slots. Army units and queens
# default to 0; counts of workers and larva are in the resource scalars anyway.
_OWN_UNIT_PRIORITY = {
    **{t.value: 1 for t in (
        UnitTypeId.OVERLORD, UnitTypeId.OVERLORDTRANSPORT, UnitTypeId.OVERSEER,
        UnitTypeId.OVERSEERSIEGEMODE, UnitTypeId.OVERLORDCOCOON, UnitTypeId.TRANSPORTOVERLORDCOCOON,
    )},
    **{t.value: 2 for t in (UnitTypeId.DRONE, UnitTypeId.BROODLING, UnitTypeId.LOCUSTMP, UnitTypeId.LOCUSTMPFLYING)},
    **{t.value: 3 for t in (UnitTypeId.LARVA, UnitTypeId.EGG)},
}
_OWN_STRUCTURE_PRIORITY = {
    **{t.value: 0 for t in (UnitTypeId.HATCHERY, UnitTypeId.LAIR, UnitTypeId.HIVE)},
    **{t.value: 2 for t in (
        UnitTypeId.EXTRACTOR, UnitTypeId.EXTRACTORRICH, UnitTypeId.SPINECRAWLER,
        UnitTypeId.SPINECRAWLERUPROOTED, UnitTypeId.SPORECRAWLER, UnitTypeId.SPORECRAWLERUPROOTED,
    )},
}


def _score_total(score, kind: str) -> float:
    """Minerals plus gas, over every score category, of the score's `kind` fields: "killed",
    "lost" or "friendly_fire". For all we lost, use _lost_value."""
    return float(sum(
        getattr(score, f"{kind}_{resource}_{category}")
        for resource in ("minerals", "vespene") for category in _SCORE_CATEGORIES
    ))


def _lost_value(score, categories: tuple[str, ...] = _SCORE_CATEGORIES) -> float:
    """Minerals plus gas of everything of ours that is gone, over the score categories.

    The game splits this over two counters. "friendly_fire" holds what our own side
    destroyed, and that includes every baneling that explodes on the enemy. A cancelled
    building adds its full cost to friendly_fire and takes the refund off "lost", so
    "lost" alone goes down. Only the sum is the real loss (tests/reward_check.py)."""
    return float(sum(
        getattr(score, f"{kind}_{resource}_{category}", 0.0)
        for kind in ("lost", "friendly_fire") for resource in ("minerals", "vespene") for category in categories
    ))


class TypeIndexedUnits(Units):
    """Units whose type filters (`units(X)`, `units.of_type(...)`) use a per-step index.

    python-sc2's `of_type` scans every unit on each call; the scaffold makes dozens of
    such calls per step. The index is built lazily on the first type query and keeps
    the original unit order. Rebuilt if the list length changes.
    """

    def __init__(self, units, bot_object):
        super().__init__(units, bot_object)
        self._type_index: dict[UnitTypeId, list[tuple[int, Unit]]] | None = None
        self._indexed_len = -1

    def _index(self) -> dict[UnitTypeId, list[tuple[int, Unit]]]:
        if self._type_index is None or self._indexed_len != len(self):
            index: dict[UnitTypeId, list[tuple[int, Unit]]] = {}
            for pos, unit in enumerate(self):
                index.setdefault(unit.type_id, []).append((pos, unit))
            self._type_index = index
            self._indexed_len = len(self)
        return self._type_index

    def of_type(self, other: UnitTypeId | Iterable[UnitTypeId]) -> Units:
        index = self._index()
        if isinstance(other, UnitTypeId):
            return Units([u for _, u in index.get(other, ())], self._bot_object)
        groups = [index[t] for t in set(other) if t in index]
        if len(groups) == 1:
            return Units([u for _, u in groups[0]], self._bot_object)
        merged = sorted((pair for group in groups for pair in group), key=lambda pair: pair[0])
        return Units([u for _, u in merged], self._bot_object)

    def __call__(self, unit_types: UnitTypeId | Iterable[UnitTypeId]) -> Units:
        return self.of_type(unit_types)


def nearest_cells(n_in: int, n_out: int) -> np.ndarray:
    """Which of n_in cells each of n_out cells shows, resizing to the nearest one: the same
    cells as torch's F.interpolate(mode="nearest"), which the networks were trained with."""
    if n_in == n_out:
        return np.arange(n_out)
    cells = np.floor(np.arange(n_out, dtype=np.float32) * (np.float32(n_in) / np.float32(n_out)))
    return np.minimum(cells.astype(np.int64), n_in - 1)


class Scaffold(BotAI):
    def _prepare_units(self) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
        super()._prepare_units()
        self.units = TypeIndexedUnits(self.units, self)
        self.structures = TypeIndexedUnits(self.structures, self)

    def __init__(
        self,
        entity_budgets: tuple[int, int, int, int] = ENTITY_BUDGETS,
        reward_weights: dict[str, float] | None = None,
        log_level: int = 0,
        min_attack_supply: float = 4.0,
        min_attack_units: int = 4,
        attack_defend_radius: float = 50.0,
    ):
        super().__init__()
        self.entity_budgets = tuple(int(b) for b in entity_budgets)
        self.max_entities = sum(self.entity_budgets)
        self.observation_space = (
            (N_SPATIAL_CHANNELS, SPATIAL_SIZE, SPATIAL_SIZE),
            N_RESOURCE_FEATURES,
            (self.max_entities, N_ENTITY_FEATURES),
        )
        self.total_actions = len(ACTION_IDS)
        self.unit_command_uses_self_do = True

        # Weights of the shaped reward (_shaped_reward): of the potential's terms, which
        # each run from 0 to 1 (_potential_terms), and of the per-step trade reward
        # (_trade_reward). reward_weights overrides some of them. All of Φ together is
        # worth at most their sum, 4.75, under the result's 10 (agent.WIN_REWARD).
        self._reward_weights = {
            "workers":     1.00,
            "townhalls":   0.50,
            "army":        1.50,
            "tech":        0.50,
            "base_safety": 0.50,
            "spending":    0.50,
            "supply":      0.25,
            "trade":       1.00,
        }
        if reward_weights:
            unknown = sorted(set(reward_weights) - set(self._reward_weights))
            if unknown:
                raise ValueError(f"Unknown reward weights: {unknown}")
            self._reward_weights.update({key: float(w) for key, w in reward_weights.items()})
        # The discount the shaped reward assumes; StarAgent sets its own PPO gamma.
        self.gamma = 1.0
        self._spell_ready_at: dict[int, float] = {}   # see cast_spells
        self._log_level = log_level
        self._min_attack_supply = float(min_attack_supply)
        self._min_attack_units = int(min_attack_units)
        self._attack_defend_radius = float(attack_defend_radius)
        self.army_units = [
            UnitTypeId.ZERGLING, UnitTypeId.BANELING, UnitTypeId.HYDRALISK,
            UnitTypeId.MUTALISK, UnitTypeId.ROACH, UnitTypeId.CORRUPTOR,
            UnitTypeId.BROODLORD, UnitTypeId.ULTRALISK, UnitTypeId.INFESTOR,
            UnitTypeId.LURKERMP, UnitTypeId.RAVAGER, UnitTypeId.SWARMHOSTMP, UnitTypeId.VIPER,
        ]
        self.worker_types = [UnitTypeId.DRONE, UnitTypeId.PROBE, UnitTypeId.SCV]
        self.structure_types = [
            UnitTypeId.SPAWNINGPOOL, UnitTypeId.HYDRALISKDEN, UnitTypeId.SPIRE,
            UnitTypeId.ROACHWARREN, UnitTypeId.BANELINGNEST, UnitTypeId.INFESTATIONPIT,
            UnitTypeId.GREATERSPIRE, UnitTypeId.SPINECRAWLER, UnitTypeId.SPORECRAWLER,
            UnitTypeId.EVOLUTIONCHAMBER, UnitTypeId.ULTRALISKCAVERN,
            UnitTypeId.NYDUSCANAL, UnitTypeId.LURKERDENMP,
            UnitTypeId.HATCHERY, UnitTypeId.LAIR, UnitTypeId.HIVE,
        ]
        self._cumulative_stats = {
            "workers_created": 0,
            "army_units_created": 0,
            "structures_built": 0,
            "units_lost": 0,
            "structures_lost": 0,
            "enemy_units_killed": 0,
            "enemy_structures_destroyed": 0,
            "enemy_units_killed_value": 0.0,
            "enemy_structures_destroyed_value": 0.0,
            "units_lost_value": 0.0,
            "structures_lost_value": 0.0,
            "spells_cast": 0,
        }
        self._reset_performance_accumulator()
        self._prev_metrics = None
        self._prev_score_cumulative = None
        self._income_ema = 0.0
        self._income_prev = None
        self.unit_tags_received_action = set()

    # =========================================================================
    # OBSERVATION
    # =========================================================================

    def get_observation(self):
        """Returns (spatial, resources, entities); see OBSERVATION SPEC at the top."""
        size = SPATIAL_SIZE
        map_w, map_h = self.game_info.map_size
        map_diag = math.hypot(map_w, map_h)
        bases = self._base_positions()

        own_structures = [s for s in self.structures if s._proto.unit_type not in _CREEP_TUMOR_IDS]
        enemy_structures = [s for s in self.enemy_structures if s._proto.unit_type not in _CREEP_TUMOR_IDS]
        groups = (
            (ENTITY_GROUP_OWN_UNIT, list(self.units), _OWN_UNIT_PRIORITY, False),
            (ENTITY_GROUP_ENEMY_UNIT, list(self.enemy_units), None, True),
            (ENTITY_GROUP_OWN_STRUCTURE, own_structures, _OWN_STRUCTURE_PRIORITY, False),
            (ENTITY_GROUP_ENEMY_STRUCTURE, enemy_structures, None, True),
        )

        entities = np.zeros((self.max_entities, N_ENTITY_FEATURES), dtype=np.float32)
        densities = []
        offset = 0
        for (group, units, priority, nearest_first), budget in zip(groups, self.entity_budgets):
            positions = self._positions(units)
            densities.append(self._density_layer(positions, map_w, map_h, size))
            rows = self._entity_rows(units, positions, group, budget, bases, priority, nearest_first,
                                     map_w, map_h, map_diag)
            entities[offset:offset + len(rows)] = rows
            offset += budget

        visibility = self.state.visibility.data_numpy.astype(np.float32) / 2.0
        creep = self.state.creep.data_numpy.astype(np.float32)
        pathing = self.game_info.pathing_grid.data_numpy.astype(np.float32)
        spatial = np.stack(
            [
                self._static_height_layer(size, size),
                self._resize_map(visibility, size, size),
                self._resize_map(creep, size, size),
                self._resize_map(pathing, size, size),
                *densities,
            ],
            axis=0,
        )

        enemy_race = self.enemy_race
        resources = np.array(
            [
                min(self.vespene / 1000.0, 1.0),
                min(self.minerals / 1500.0, 1.0),
                self.supply_used / 200.0,
                self.supply_cap / 200.0,
                min(self.time / GAME_TIME_NORM, 1.0),
                self.units(UnitTypeId.DRONE).amount / 50.0,
                self.units.of_type(set(self.army_units)).amount / 100.0,
                min(self.larva.amount / 20.0, 1.0),
                min(self._update_income_ema() / INCOME_NORM, 2.0),
                self.supply_army / 200.0,
                self.townhalls.amount / 6.0,
                min(len(self.enemy_units) / 50.0, 2.0),
                min(len(enemy_structures) / 30.0, 2.0),
                float(enemy_race == Race.Terran),
                float(enemy_race == Race.Zerg),
                float(enemy_race == Race.Protoss),
            ],
            dtype=np.float32,
        )
        return spatial, resources, entities

    def _base_positions(self) -> np.ndarray:
        if self.townhalls:
            return np.array([(t._proto.pos.x, t._proto.pos.y) for t in self.townhalls], dtype=np.float32)
        return np.array([tuple(self.start_location)], dtype=np.float32)

    @staticmethod
    def _positions(units) -> np.ndarray:
        if not units:
            return np.zeros((0, 2), dtype=np.float32)
        return np.array([(u._proto.pos.x, u._proto.pos.y) for u in units], dtype=np.float32)

    @staticmethod
    def _density_layer(positions: np.ndarray, map_w: float, map_h: float, size: int) -> np.ndarray:
        """Log count of units per cell, same [y, x] layout as the terrain layers."""
        grid = np.zeros(size * size, dtype=np.float32)
        if len(positions):
            cols = np.clip((positions[:, 0] / map_w * size).astype(np.int64), 0, size - 1)
            rows = np.clip((positions[:, 1] / map_h * size).astype(np.int64), 0, size - 1)
            np.add.at(grid, rows * size + cols, 1.0)
        return np.minimum(np.log1p(grid) / math.log1p(16.0), 1.0).reshape(size, size)

    @staticmethod
    def _entity_rows(units, positions, group, budget, bases, priority, nearest_first,
                     map_w, map_h, map_diag) -> np.ndarray:
        """Token rows for up to `budget` units of one group, most relevant first.

        Reads fields straight from the protobuf: python-sc2's properties (weapon_cooldown
        especially) cost tens of microseconds each, and this runs for ~150 units per step.
        """
        if not units:
            return np.zeros((0, N_ENTITY_FEATURES), dtype=np.float32)
        dist = np.sqrt(((positions[:, None, :] - bases[None, :, :]) ** 2).sum(-1)).min(axis=1)
        order = range(len(units))
        if nearest_first:
            order = np.argsort(dist, kind="stable")
        elif priority:
            order = sorted(order, key=lambda i: priority.get(units[i]._proto.unit_type, 0))
        rows = []
        for i in list(order)[:budget]:
            p = units[i]._proto
            health_max, shield_max, energy_max = p.health_max, p.shield_max, p.energy_max
            rows.append((
                p.unit_type + 1,
                group,
                p.health / health_max if health_max > 0 else 0.0,
                p.shield / shield_max if shield_max > 0 else 0.0,
                p.energy / energy_max if energy_max > 0 else 0.0,
                positions[i, 0] / map_w,
                positions[i, 1] / map_h,
                float(p.is_flying),
                float(p.is_burrowed),
                p.build_progress,
                min(max(p.weapon_cooldown, 0.0), 32.0) / 32.0,
                float(p.display_type == _SNAPSHOT),
                min(dist[i] / map_diag, 1.0),
            ))
        return np.array(rows, dtype=np.float32)

    def _update_income_ema(self) -> float:
        """Minerals collected per game second, smoothed over ~INCOME_EMA_SECONDS."""
        collected = float(getattr(self.state.score, "collected_minerals", 0.0))
        now = self.time
        prev = self._income_prev
        if prev is None or now < prev[1]:
            self._income_ema = 0.0
        elif now > prev[1]:
            dt = now - prev[1]
            rate = max(0.0, collected - prev[0]) / dt
            self._income_ema += (1.0 - math.exp(-dt / INCOME_EMA_SECONDS)) * (rate - self._income_ema)
        self._income_prev = (collected, now)
        return self._income_ema

    def _static_height_layer(self, target_h: int, target_w: int) -> np.ndarray:
        """Terrain height never changes within a game, so resize it once per game."""
        terrain = self.game_info.terrain_height
        cached = getattr(self, "_height_layer_cache", None)
        if cached is None or cached[0] is not terrain or cached[1] != (target_h, target_w):
            height = terrain.data_numpy.astype(np.float32) / 255.0
            cached = (terrain, (target_h, target_w), self._resize_map(height, target_h, target_w))
            self._height_layer_cache = cached
        return cached[2]

    @staticmethod
    def _resize_map(layer: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        if layer.shape == (target_h, target_w):
            return layer.astype(np.float32)
        rows, cols = nearest_cells(layer.shape[0], target_h), nearest_cells(layer.shape[1], target_w)
        return layer[rows[:, None], cols].astype(np.float32)

    @staticmethod
    def _resize_map_channels(layer: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        if layer.shape[1:] == (target_h, target_w):
            return layer.astype(np.float32)
        rows, cols = nearest_cells(layer.shape[1], target_h), nearest_cells(layer.shape[2], target_w)
        return layer[:, rows[:, None], cols].astype(np.float32)

    # =========================================================================
    # ACTION DISPATCH
    # =========================================================================

    ACTION_NAMES = ACTION_NAMES

    @staticmethod
    def _decode_param(raw: float, lo: int, hi: int) -> int:
        """Map a sigmoid output in [0, 1] to an integer in [lo, hi]."""
        if not np.isfinite(raw):
            return lo
        return max(lo, min(hi, round(lo + raw * (hi - lo))))

    async def _execute_action(self, action_idx: int, action_params=None):
        """Execute action_idx, using action_params (length-N_ACTION_PARAMS float array/tensor
        in [0,1]) to modulate quantity and aggression.

        param[0] = quantity  (number of units/orders to issue, scaled per action)
        param[1] = aggression (0 = cautious, 1 = fully commit; used by military actions)
        param[2] = location_x (for attack/retreat to location: normalized x coord 0-1)
        param[3] = location_y (for attack/retreat to location: normalized y coord 0-1)
        param[4] = unused
        param[5] = unused
        """
        # Extract param values safely
        if action_params is not None:
            try:
                p0 = float(action_params[0])  # quantity
                p1 = float(action_params[1])  # aggression
                p2 = float(action_params[2])  # target_x
                p3 = float(action_params[3])  # target_y
                p4 = float(action_params[4])  # retreat_x
                p5 = float(action_params[5])  # retreat_y
            except Exception:
                p0, p1, p2, p3, p4, p5 = 0.5, 0.5, 0.0, 0.0, 0.0, 0.0
        else:
            p0, p1, p2, p3, p4, p5 = 0.5, 0.5, 0.0, 0.0, 0.0, 0.0

        if not np.isfinite(p0):
            p0 = 0.5
        if not np.isfinite(p1):
            p1 = 0.5
        if not np.isfinite(p2):
            p2 = 0.0
        if not np.isfinite(p3):
            p3 = 0.0
        if not np.isfinite(p4):
            p4 = 0.0
        if not np.isfinite(p5):
            p5 = 0.0

        def qty(lo, hi):
            return self._decode_param(p0, lo, hi)

        def _get_position_from_params(px: float, py: float) -> Point2 | None:
            """Convert normalized (0-1) params to map coordinates."""
            if px < 0.01 and py < 0.01:
                return None
            map_size = self.game_info.map_size
            x = px * map_size.width
            y = py * map_size.height
            return Point2((x, y))

        if action_idx == 0:   return False
        # ── ECONOMY ──────────────────────────────────────────────────────────
        if action_idx == 1:   return await self.manage_economy(max_orders=qty(1, 6))
        if action_idx == 2:   return await self.saturate_gas()
        if action_idx == 3:   return await self.ensure_supply(max_overlords=qty(1, 4))
        if action_idx == 4:   return await self.expand()
        if action_idx == 5:   return await self.train_queen(n=qty(1, 3))
        if action_idx == 6:   return await self.inject_larva()
        if action_idx == 7:   return await self.spread_creep()
        if action_idx == 8:   return await self.transfuse()
        # ── STRUCTURES ───────────────────────────────────────────────────────
        if action_idx == 9:   return await self.build_spawning_pool()
        if action_idx == 10:  return await self.build_roach_warren()
        if action_idx == 11:  return await self.build_baneling_nest()
        if action_idx == 12:  return await self.build_evolution_chamber()
        if action_idx == 13:  return await self.build_spine_crawler()
        if action_idx == 14:  return await self.build_spore_crawler()
        if action_idx == 15:  return await self.morph_to_lair()
        if action_idx == 16:  return await self.build_hydralisk_den()
        if action_idx == 17:  return await self.build_spire()
        if action_idx == 18:  return await self.build_lurker_den()
        if action_idx == 19:  return await self.build_infestation_pit()
        if action_idx == 20:  return await self.morph_to_hive()
        if action_idx == 21:  return await self.build_greater_spire()
        if action_idx == 22:  return await self.build_ultralisk_cavern()
        # ── UNIT PRODUCTION ──────────────────────────────────────────────────
        if action_idx == 23:  return await self.train_zergling(n=qty(1, 6))
        if action_idx == 24:  return await self.train_roach(n=qty(1, 5))
        if action_idx == 25:  return await self.train_mutalisk(n=qty(1, 4))
        if action_idx == 26:  return await self.train_hydralisk(n=qty(1, 5))
        if action_idx == 27:  return await self.train_lurker(n=qty(1, 3))
        if action_idx == 28:  return await self.train_ultralisk(n=qty(1, 3))
        # ── UPGRADES ─────────────────────────────────────────────────────────
        if action_idx == 29:  return await self.research_pool_upgrades()
        if action_idx == 30:  return await self.research_warren_upgrades()
        if action_idx == 31:  return await self.research_evo_upgrades()
        if action_idx == 32:  return await self.research_air_upgrades()
        if action_idx == 33:  return await self.research_special()
        # ── MILITARY ─────────────────────────────────────────────────────────
        # aggression (p1) raises the effective attack threshold: low p1 = wait for
        # a larger army; high p1 = attack with fewer units.
        # location from p2,p3 (normalized 0-1 map coords); if both < 0.01, auto-detect
        if action_idx == 34:
            target = _get_position_from_params(p2, p3)
            if target is not None:
                # Only trust param targets when they land near a real enemy target.
                snap_distance = 12.0
                snapped = None
                if self.enemy_units:
                    candidate = self.enemy_units.closest_to(target).position
                    if candidate.distance_to(target) <= snap_distance:
                        snapped = candidate
                if snapped is None and self.enemy_structures:
                    candidate = self.enemy_structures.closest_to(target).position
                    if candidate.distance_to(target) <= snap_distance:
                        snapped = candidate
                target = snapped
            return await self.attack_move(aggression=p1, target=target)
        if action_idx == 35:  return await self.defend_base(aggression=p1)
        if action_idx == 36:  return await self.harass_economy(max_units=qty(1, 8))
        if action_idx == 37:  return await self.scout()
        if action_idx == 38:  return await self.build_overseer()
        if action_idx == 39:  return await self.train_baneling(n=qty(1, 4))
        # Retreat to location then attack nearby (p2,p3 = x,y)
        if action_idx == 40:
            retreat_to = _get_position_from_params(p2, p3)
            return await self.attack_move(aggression=p1, retreat_to=retreat_to) if retreat_to else False
        if action_idx == 41:  return await self.train_corruptor(n=qty(1, 4))
        if action_idx == 42:  return await self.train_brood_lord(n=qty(1, 3))
        if action_idx == 43:  return await self.train_infestor(n=qty(1, 3))
        if action_idx == 44:  return await self.train_ravager(n=qty(1, 4))
        if action_idx == 45:  return await self.train_swarm_host(n=qty(1, 3))
        if action_idx == 46:  return await self.train_viper(n=qty(1, 2))
        return False

    # =========================================================================
    # ACTION MASK
    # =========================================================================

    async def get_action_mask(self) -> "torch.Tensor":
        """Return a boolean mask where True = action is legal right now."""
        import torch        # only arch4 uses this; arch5's game processes run without torch

        mask = torch.ones(self.total_actions, dtype=torch.bool)

        # ── pre-compute shared predicates ────────────────────────────────────
        has_pool          = self.structures(UnitTypeId.SPAWNINGPOOL).exists
        has_pool_ready    = self.structures(UnitTypeId.SPAWNINGPOOL).ready.exists
        has_lair          = self.structures(UnitTypeId.LAIR).ready.exists
        has_hive          = self.structures(UnitTypeId.HIVE).ready.exists
        has_hydra_den_r   = self.structures(UnitTypeId.HYDRALISKDEN).ready.exists
        has_spire_r       = self.structures(UnitTypeId.SPIRE).ready.exists
        has_greater_spire = self.structures(UnitTypeId.GREATERSPIRE).exists
        has_greater_spire_r = self.structures(UnitTypeId.GREATERSPIRE).ready.exists
        has_roach_warren_r= self.structures(UnitTypeId.ROACHWARREN).ready.exists
        has_baneling_nest_r = self.structures(UnitTypeId.BANELINGNEST).ready.exists
        has_infestation_pit_r = self.structures(UnitTypeId.INFESTATIONPIT).ready.exists
        has_ultralisk_cavern_r = self.structures(UnitTypeId.ULTRALISKCAVERN).ready.exists
        has_lurker_den_r  = self.structures(UnitTypeId.LURKERDENMP).ready.exists
        has_evo_r         = self.structures(UnitTypeId.EVOLUTIONCHAMBER).ready.exists
        has_hatchery      = self.townhalls.ready.exists
        has_workers       = self.workers.exists
        has_larva         = self.larva.exists
        has_queen_energy  = self.units(UnitTypeId.QUEEN).filter(lambda q: q.energy >= 25).exists
        has_zergling      = self.units(UnitTypeId.ZERGLING).ready.exists
        has_hydra         = self.units(UnitTypeId.HYDRALISK).ready.exists
        has_corruptor     = self.units(UnitTypeId.CORRUPTOR).ready.exists
        has_overlord      = self.units(UnitTypeId.OVERLORD).idle.exists
        has_army          = self.units.of_type(set(self.army_units)).ready.exists
        army_count        = self.units.of_type(set(self.army_units)).ready.amount
        army_supply       = float(self.supply_army)
        has_mutalisk      = self.units(UnitTypeId.MUTALISK).ready.exists
        baneling_count    = self.units(UnitTypeId.BANELING).ready.amount

        # Unclaimed geyser check (needed for saturate_gas)
        extractors_exist = self.structures(UnitTypeId.EXTRACTOR)
        has_unclaimed_geyser = any(
            not extractors_exist.closer_than(1.0, g)
            for th in self.townhalls.ready
            for g in self.vespene_geyser.closer_than(10, th)
        )
        # Under-saturated gas
        has_unsaturated_gas = any(
            int(getattr(e, "assigned_harvesters", 0)) < int(getattr(e, "ideal_harvesters", 3))
            for e in self.structures(UnitTypeId.EXTRACTOR).ready
        )

        # Enemy near base check (for defend/attack masks)
        enemy_close = False
        if self.enemy_units:
            base_pos = self.townhalls.center if self.townhalls else self.start_location
            if base_pos is not None:
                enemy_close = self.enemy_units.closer_than(self._attack_defend_radius, base_pos).exists

        # ── 0: no-op — always valid ───────────────────────────────────────────

        # ── 1: manage_economy ────────────────────────────────────────────────
        # Always valid — can always try to train a drone or return idle workers.

        # ── 2: saturate_gas ──────────────────────────────────────────────────
        # Valid if we can build a new extractor OR fill an existing one.
        can_build_extractor = (
            has_unclaimed_geyser and has_hatchery and has_workers
            and self.can_afford(UnitTypeId.EXTRACTOR)
        )
        can_fill_gas = has_unsaturated_gas and has_workers
        if not (can_build_extractor or can_fill_gas):
            mask[2] = False

        # ── 3: ensure_supply ─────────────────────────────────────────────────
        if not has_larva or self.supply_cap >= 200 or self.supply_left > 8:
            mask[3] = False

        # ── 4: expand ────────────────────────────────────────────────────────
        if (not self.can_afford(UnitTypeId.HATCHERY)) or (await self.get_next_expansion() is None):
            mask[4] = False

        # ── 5: train_queen ───────────────────────────────────────────────────
        if not has_pool_ready or not has_hatchery or not self.can_afford(UnitTypeId.QUEEN):
            mask[5] = False

        # ── 6: inject_larva ──────────────────────────────────────────────────
        if not has_queen_energy:
            mask[6] = False

        # ── 7: spread_creep ──────────────────────────────────────────────────
        # Only valid if there are more energy-ready queens than hatcheries
        # (so inject always takes priority).
        queens_with_energy = self.units(UnitTypeId.QUEEN).ready.filter(
            lambda q: q.energy >= 25
        ).amount
        spare_queens_for_creep = queens_with_energy > self.townhalls.ready.amount
        if not spare_queens_for_creep or not has_queen_energy:
            mask[7] = False

        # ── 8: transfuse ─────────────────────────────────────────────────────
        queen_can_transfuse = self.units(UnitTypeId.QUEEN).filter(lambda q: q.energy >= 50).exists
        injured             = self.units.filter(lambda u: u.is_mine and u.health < u.health_max * 0.9).exists
        if not queen_can_transfuse or not injured:
            mask[8] = False

        # ── 9: build_spawning_pool ───────────────────────────────────────────
        if has_pool or not has_hatchery or not self.can_afford(UnitTypeId.SPAWNINGPOOL):
            mask[9] = False

        # ── 10: build_roach_warren ───────────────────────────────────────────
        if (
            self.structures(UnitTypeId.ROACHWARREN).exists
            or not has_pool_ready
            or not self.can_afford(UnitTypeId.ROACHWARREN)
        ):
            mask[10] = False

        # ── 11: build_baneling_nest ──────────────────────────────────────────
        if (
            self.structures(UnitTypeId.BANELINGNEST).exists
            or not has_pool_ready
            or not self.can_afford(UnitTypeId.BANELINGNEST)
        ):
            mask[11] = False

        # ── 12: build_evolution_chamber ──────────────────────────────────────
        if (
            self.structures(UnitTypeId.EVOLUTIONCHAMBER).exists
            or not has_pool_ready
            or not self.can_afford(UnitTypeId.EVOLUTIONCHAMBER)
        ):
            mask[12] = False

        # ── 13: build_spine_crawler ──────────────────────────────────────────
        if (
            not has_hatchery or not has_workers
            or not has_pool_ready
            or not self.can_afford(UnitTypeId.SPINECRAWLER)
            or self.already_pending(UnitTypeId.SPINECRAWLER)
        ):
            mask[13] = False

        # ── 14: build_spore_crawler ──────────────────────────────────────────
        if (
            not has_hatchery or not has_workers
            or not has_pool_ready
            or not self.can_afford(UnitTypeId.SPORECRAWLER)
            or self.already_pending(UnitTypeId.SPORECRAWLER)
        ):
            mask[14] = False

        # ── 15: morph_to_lair ────────────────────────────────────────────────
        if (
            has_lair or has_hive
            or not has_pool_ready
            or not self.can_afford(UnitTypeId.LAIR)
            or not self.structures(UnitTypeId.HATCHERY).ready.exists
        ):
            mask[15] = False

        # ── 16: build_hydralisk_den ──────────────────────────────────────────
        if (
            self.structures(UnitTypeId.HYDRALISKDEN).exists
            or not has_lair
            or not self.can_afford(UnitTypeId.HYDRALISKDEN)
        ):
            mask[16] = False

        # ── 17: build_spire ──────────────────────────────────────────────────
        if (
            self.structures(UnitTypeId.SPIRE).exists
            or self.structures(UnitTypeId.GREATERSPIRE).exists
            or not has_lair
            or not self.can_afford(UnitTypeId.SPIRE)
        ):
            mask[17] = False

        # ── 18: build_lurker_den ─────────────────────────────────────────────
        if (
            self.structures(UnitTypeId.LURKERDENMP).exists
            or not has_lair
            or not self.can_afford(UnitTypeId.LURKERDENMP)
        ):
            mask[18] = False

        # ── 19: build_infestation_pit ────────────────────────────────────────
        if (
            self.structures(UnitTypeId.INFESTATIONPIT).exists
            or not has_lair
            or not self.can_afford(UnitTypeId.INFESTATIONPIT)
        ):
            mask[19] = False

        # ── 20: morph_to_hive ────────────────────────────────────────────────
        if (
            has_hive
            or not has_lair
            or not self.can_afford(UnitTypeId.HIVE)
        ):
            mask[20] = False

        # ── 21: build_greater_spire ──────────────────────────────────────────
        if (
            has_greater_spire
            or not has_spire_r
            or not has_hive
            or not self.can_afford(UnitTypeId.GREATERSPIRE)
        ):
            mask[21] = False

        # ── 22: build_ultralisk_cavern ───────────────────────────────────────
        if (
            self.structures(UnitTypeId.ULTRALISKCAVERN).exists
            or not has_hive
            or not self.can_afford(UnitTypeId.ULTRALISKCAVERN)
        ):
            mask[22] = False

        # ── 23: train_t1_army (lings / banelings) ────────────────────────────
        # Valid if pool ready and larva available.
        if not has_pool_ready or not has_larva:
            mask[23] = False

        # ── 24: train_roach ──────────────────────────────────────────────────
        if not has_roach_warren_r or not has_larva:
            mask[24] = False

        # ── 25: train_mutalisk / 41: train_corruptor ─────────────────────────
        if not has_spire_r or not has_larva:
            mask[25] = False
            mask[41] = False

        # ── 26: train_hydralisk ──────────────────────────────────────────────
        if not has_hydra_den_r or not has_larva:
            mask[26] = False

        # ── 27: train_lurker ─────────────────────────────────────────────────
        if not has_lurker_den_r or not has_hydra or not self.can_afford(UnitTypeId.LURKERMP):
            mask[27] = False

        # ── 28: train_ultralisk ──────────────────────────────────────────────
        if not has_ultralisk_cavern_r or not has_larva:
            mask[28] = False

        # ── 42: train_brood_lord (morphs a corruptor) ────────────────────────
        if not has_greater_spire_r or not has_corruptor or not self.can_afford(UnitTypeId.BROODLORD):
            mask[42] = False

        # ── 43: train_infestor / 45: train_swarm_host ────────────────────────
        if not has_infestation_pit_r or not has_larva:
            mask[43] = False
            mask[45] = False

        # ── 44: train_ravager (morphs a roach) ───────────────────────────────
        if (
            not has_roach_warren_r
            or not self.units(UnitTypeId.ROACH).ready.exists
            or not self.can_afford(UnitTypeId.RAVAGER)
        ):
            mask[44] = False

        # ── 46: train_viper ──────────────────────────────────────────────────
        if not has_hive or not has_larva:
            mask[46] = False

        # ── 29: research_pool_upgrades ───────────────────────────────────────
        can_ling_speed = (
            has_pool_ready
            and not self.already_pending_upgrade(UpgradeId.ZERGLINGMOVEMENTSPEED)
            and self.can_afford(UpgradeId.ZERGLINGMOVEMENTSPEED)
        )
        if not can_ling_speed:
            mask[29] = False

        # ── 30: research_warren_upgrades ─────────────────────────────────────
        can_roach_speed = (
            has_roach_warren_r
            and not self.already_pending_upgrade(UpgradeId.GLIALRECONSTITUTION)
            and self.can_afford(UpgradeId.GLIALRECONSTITUTION)
        )
        can_burrow = (
            (has_lair or has_hive)
            and not self.already_pending_upgrade(UpgradeId.BURROW)
            and self.can_afford(UpgradeId.BURROW)
        )
        if not (can_roach_speed or can_burrow):
            mask[30] = False

        # ── 31: research_evo_upgrades ────────────────────────────────────────
        _evo_upgrades = [
            UpgradeId.ZERGGROUNDARMORSLEVEL1, UpgradeId.ZERGGROUNDARMORSLEVEL2,
            UpgradeId.ZERGGROUNDARMORSLEVEL3, UpgradeId.ZERGMELEEWEAPONSLEVEL1,
            UpgradeId.ZERGMELEEWEAPONSLEVEL2, UpgradeId.ZERGMELEEWEAPONSLEVEL3,
        ]
        can_evo = has_evo_r and any(
            not self.already_pending_upgrade(u) and self.can_afford(u)
            for u in _evo_upgrades
        )
        if not can_evo:
            mask[31] = False

        # ── 32: research_air_upgrades ────────────────────────────────────────
        can_flyer_atk = (
            has_spire_r
            and not self.already_pending_upgrade(UpgradeId.ZERGFLYERWEAPONSLEVEL1)
            and self.can_afford(UpgradeId.ZERGFLYERWEAPONSLEVEL1)
        )
        can_hydra_rng = (
            has_hydra_den_r
            and not self.already_pending_upgrade(UpgradeId.EVOLVEGROOVEDSPINES)
            and self.can_afford(UpgradeId.EVOLVEGROOVEDSPINES)
        )
        can_hydra_spd = (
            has_hydra_den_r
            and not self.already_pending_upgrade(UpgradeId.EVOLVEMUSCULARAUGMENTS)
            and self.can_afford(UpgradeId.EVOLVEMUSCULARAUGMENTS)
        )
        if not (can_flyer_atk or can_hydra_rng or can_hydra_spd):
            mask[32] = False

        # ── 33: research_special (neural, baneling speed) ────────────────────
        can_neural = (
            has_infestation_pit_r
            and not self.already_pending_upgrade(UpgradeId.NEURALPARASITE)
            and self.can_afford(UpgradeId.NEURALPARASITE)
        )
        can_bane_spd = (
            has_baneling_nest_r
            and not self.already_pending_upgrade(UpgradeId.CENTRIFICALHOOKS)
            and self.can_afford(UpgradeId.CENTRIFICALHOOKS)
        )
        if not (can_neural or can_bane_spd):
            mask[33] = False

        # ── 34: attack_push ──────────────────────────────────────────────────
        min_supply = max(0.0, self._min_attack_supply)
        min_units  = max(0, self._min_attack_units)
        if not has_army or (
            (army_supply < min_supply or army_count < min_units) and not enemy_close
        ):
            mask[34] = False

        # ── 35: defend_base ──────────────────────────────────────────────────
        if not has_army or not enemy_close:
            mask[35] = False

        # ── 36: harass_economy ───────────────────────────────────────────────
        # Valid if we have any zergling or mutalisk and know where the enemy is
        has_harasser = has_zergling or has_mutalisk
        has_harass_target = bool(
            self.enemy_units.of_type(set(self.worker_types)).exists
            or self.enemy_start_locations
        )
        if not has_harasser or not has_harass_target:
            mask[36] = False

        # ── 37: scout ────────────────────────────────────────────────────────
        if not has_zergling and not self.units(UnitTypeId.OVERLORD).idle.exists:
            mask[37] = False

        # ── 38: build_overseer ───────────────────────────────────────────────
        if (
            not has_overlord
            or not (has_lair or has_hive)
            or not self.can_afford(UnitTypeId.OVERSEER)
        ):
            mask[38] = False

        # ── 39: train_baneling ───────────────────────────────────────────────
        # Only allow if we have nest + lings, and banelings are not over the cap.
        baneling_ratio_cap = 0.30
        baneling_ratio = baneling_count / max(1, army_count)
        if (
            not has_baneling_nest_r
            or not has_zergling
            or not self.can_afford(UnitTypeId.BANELING)
            or baneling_ratio >= baneling_ratio_cap
        ):
            mask[39] = False

        # ── 40: retreat_to_location ─────────────────────────────────────────
        # Requires army (like attack_move)
        min_supply = max(0.0, self._min_attack_supply)
        min_units = max(0, self._min_attack_units)
        if not has_army or (
            (army_supply < min_supply or army_count < min_units) and not enemy_close
        ):
            mask[40] = False

        return mask

    # =========================================================================
    # ECONOMY ACTIONS
    # =========================================================================

    async def manage_economy(self, max_orders: int = 6) -> bool:
        """Train drones up to ideal count (up to max_orders per call) and
        return idle workers to minerals.
        """
        acted = False
        ideal_workers = self.townhalls.amount * 16 + self.structures(UnitTypeId.EXTRACTOR).ready.amount * 3
        drones_to_train = min(
            max_orders,
            max(0, min(ideal_workers, 70) - self.workers.amount),
        )
        for _ in range(drones_to_train):
            larva = self._available_larva()
            if not larva or not self.can_afford(UnitTypeId.DRONE) or self.supply_left < 1:
                break
            self.do(larva.random.train(UnitTypeId.DRONE))
            acted = True

        gatherable = self.workers.filter(lambda w: not w.is_constructing_scv)
        if gatherable.idle and self.mineral_field:
            for w in list(gatherable.idle)[:max_orders]:
                self.do(w.gather(self.mineral_field.closest_to(w)))
                acted = True
        return acted

    async def saturate_gas(self) -> bool:
        """Build extractors on unclaimed geysers, then fill under-saturated ones.

        Replaces the original build_extractor + send_drone_gas + gather_vespene
        trio, which were three separate actions doing overlapping things.
        """
        acted = False

        # Build extractors on unclaimed geysers near ready townhalls
        if self.can_afford(UnitTypeId.EXTRACTOR):
            for th in self.townhalls.ready:
                for geyser in self.vespene_geyser.closer_than(10, th):
                    if self.structures(UnitTypeId.EXTRACTOR).closer_than(1.0, geyser):
                        continue
                    worker = self.select_build_worker(geyser.position)
                    if worker:
                        self.do(worker.build(UnitTypeId.EXTRACTOR, geyser))
                        acted = True
                        break  # one per call to avoid spending too many drones

        # Fill under-saturated extractors
        for extractor in self.structures(UnitTypeId.EXTRACTOR).ready:
            assigned = int(getattr(extractor, "assigned_harvesters", 0))
            ideal    = int(getattr(extractor, "ideal_harvesters", 3))
            if assigned >= ideal:
                continue
            # Prefer idle workers, fall back to any worker
            if self.workers.idle:
                worker = self.workers.idle.random
            elif self.workers:
                worker = self.workers.random
            else:
                break
            self.do(worker.gather(extractor))
            acted = True

        return acted

    async def ensure_supply(self, max_overlords: int = 4) -> bool:
        """Train overlords until supply headroom >= 8 or cap == 200.

        Replaces both the original train_overlord + ensure_overlord_buffer
        actions.  One action is enough; the mask only enables it when supply
        is actually tight.
        """
        if self.supply_cap >= 200:
            return False
        issued = 0
        while self.supply_left < 8 and self.supply_cap < 200 and issued < max_overlords:
            if not (self.larva and self.can_afford(UnitTypeId.OVERLORD)):
                break
            self.do(self.larva.random.train(UnitTypeId.OVERLORD))
            issued += 1
        return issued > 0

    async def expand(self) -> bool:
        if not self.can_afford(UnitTypeId.HATCHERY):
            return False
        if await self.get_next_expansion() is None:
            return False
        return bool(await self.expand_now())

    # =========================================================================
    # QUEEN ACTIONS  (unchanged logic, cleaned up)
    # =========================================================================

    async def train_queen(self, n: int = 1) -> bool:
        if not self.structures(UnitTypeId.SPAWNINGPOOL).ready or not self.can_afford(UnitTypeId.QUEEN):
            return False
        issued = 0
        for hatchery in self.townhalls.ready:
            if issued >= n:
                break
            if self.already_pending(UnitTypeId.QUEEN) >= self.townhalls.amount:
                break
            if not self.can_afford(UnitTypeId.QUEEN):
                break
            self.do(hatchery.train(UnitTypeId.QUEEN))
            issued += 1
        return issued > 0

    async def inject_larva(self) -> bool:
        queens = self.units(UnitTypeId.QUEEN).ready.filter(lambda q: q.energy >= 25)
        if not queens or not self.townhalls.ready:
            return False
        issued = False
        for i, hatch in enumerate(list(self.townhalls.ready)):
            if i >= queens.amount:
                break
            self.do(queens[i](AbilityId.EFFECT_INJECTLARVA, hatch))
            issued = True
        return issued

    async def spread_creep(self) -> bool:
        """Drop creep tumors using a fast numpy candidate search.

        Only queens with ≥25 energy that are NOT needed for inject are used,
        so inject always takes priority over spreading.
        """
        # Only use queens whose energy won't be needed for inject this step
        hatch_count = self.townhalls.ready.amount
        inject_queens = self.units(UnitTypeId.QUEEN).ready.filter(
            lambda q: q.energy >= 25
        ).amount
        # Queens beyond the hatchery count are free to spread creep
        free_queen_count = max(0, inject_queens - hatch_count)
        if free_queen_count == 0:
            return False

        creep_grid = self.state.creep
        if creep_grid is None:
            return False

        creep_arr = creep_grid.data_numpy  # shape (H, W), dtype uint8
        tumors = list(self.structures.of_type(
            {UnitTypeId.CREEPTUMOR, UnitTypeId.CREEPTUMORBURROWED}
        ))
        tumor_positions = np.array(
            [[t.position.x, t.position.y] for t in tumors], dtype=np.float32
        ) if tumors else None

        # Candidate cells: creep edge (adjacent to non-creep)
        creep_bool = creep_arr > 0
        if creep_bool.size == 0:
            return False
        pad = np.pad(creep_bool, 1, mode="constant", constant_values=False)
        up = pad[:-2, 1:-1]
        down = pad[2:, 1:-1]
        left = pad[1:-1, :-2]
        right = pad[1:-1, 2:]
        edge_mask = creep_bool & (~up | ~down | ~left | ~right)
        ys, xs = np.where(edge_mask)
        if len(xs) == 0:
            return False

        acted = False
        free_queens = self.units(UnitTypeId.QUEEN).ready.filter(
            lambda q: q.energy >= 25
        )
        for queen in list(free_queens)[:free_queen_count]:
            qx, qy = queen.position.x, queen.position.y

            # Restrict candidates to a sensible radius around the queen
            dist_sq = (xs - qx) ** 2 + (ys - qy) ** 2
            nearby = (dist_sq >= 25) & (dist_sq <= 400)  # 5–20 tiles
            if not nearby.any():
                continue

            cxs, cys = xs[nearby], ys[nearby]

            # Filter out cells too close to existing tumors
            if tumor_positions is not None:
                pts = np.stack([cxs, cys], axis=1).astype(np.float32)
                # min distance to any tumor for each candidate
                diffs = pts[:, None, :] - tumor_positions[None, :, :]  # (N, T, 2)
                min_tumor_dist = np.sqrt((diffs ** 2).sum(axis=2)).min(axis=1)
                cxs = cxs[min_tumor_dist >= 8]
                cys = cys[min_tumor_dist >= 8]

            if len(cxs) == 0:
                continue

            # Pick the candidate closest to the queen
            d2 = (cxs - qx) ** 2 + (cys - qy) ** 2
            best = np.argmin(d2)
            target = Point2((float(cxs[best]), float(cys[best])))
            self.do(queen(AbilityId.BUILD_CREEPTUMOR_QUEEN, target))
            acted = True

        return acted

    async def transfuse(self) -> bool:
        queens = self.units(UnitTypeId.QUEEN).filter(lambda q: q.energy >= 50)
        if not queens:
            return False
        injured = self.units.filter(lambda u: u.is_mine and u.health < u.health_max * 0.9)
        if not injured:
            return False
        self.do(queens.first(AbilityId.TRANSFUSION_TRANSFUSION, injured.first))
        return True

    # =========================================================================
    # STRUCTURE BUILDERS  (unchanged logic)
    # =========================================================================

    async def build_spawning_pool(self) -> bool:
        if self.structures(UnitTypeId.SPAWNINGPOOL).exists or not self.townhalls.ready:
            return False
        if not self.can_afford(UnitTypeId.SPAWNINGPOOL):
            return False
        pos = self.townhalls.ready.first.position.towards(self.game_info.map_center, 5)
        return bool(await self.build(UnitTypeId.SPAWNINGPOOL, near=pos))

    async def build_roach_warren(self) -> bool:
        if self.structures(UnitTypeId.ROACHWARREN).exists or not self.townhalls.ready:
            return False
        if not self.structures(UnitTypeId.SPAWNINGPOOL).ready or not self.can_afford(UnitTypeId.ROACHWARREN):
            return False
        pos = self.townhalls.ready.first.position.towards(self.game_info.map_center, 5)
        return bool(await self.build(UnitTypeId.ROACHWARREN, near=pos))

    async def build_baneling_nest(self) -> bool:
        if self.structures(UnitTypeId.BANELINGNEST).exists or not self.townhalls.ready:
            return False
        if not self.structures(UnitTypeId.SPAWNINGPOOL).ready or not self.can_afford(UnitTypeId.BANELINGNEST):
            return False
        pos = self.townhalls.ready.first.position.towards(self.game_info.map_center, 5)
        return bool(await self.build(UnitTypeId.BANELINGNEST, near=pos))

    async def build_evolution_chamber(self) -> bool:
        if self.structures(UnitTypeId.EVOLUTIONCHAMBER).exists or not self.townhalls.ready:
            return False
        if not self.can_afford(UnitTypeId.EVOLUTIONCHAMBER):
            return False
        pos = self.townhalls.ready.first.position.towards(self.game_info.map_center, 5)
        return bool(await self.build(UnitTypeId.EVOLUTIONCHAMBER, near=pos))

    async def build_spine_crawler(self) -> bool:
        if self.already_pending(UnitTypeId.SPINECRAWLER):
            return False
        if (
            not self.structures(UnitTypeId.SPAWNINGPOOL).ready
            or not self.can_afford(UnitTypeId.SPINECRAWLER)
            or not self.townhalls.ready
            or not self.workers
        ):
            return False
        max_spines_per_base = 2
        defense_radius = 10
        target_th = None
        for th in self.townhalls.ready:
            nearby_spines = self.structures(UnitTypeId.SPINECRAWLER).closer_than(defense_radius, th.position)
            if nearby_spines.amount < max_spines_per_base:
                target_th = th
                break
        if target_th is None:
            return False
        pos = target_th.position.towards(self.game_info.map_center, 7)
        return bool(await self.build(UnitTypeId.SPINECRAWLER, near=pos))

    async def build_spore_crawler(self) -> bool:
        if self.already_pending(UnitTypeId.SPORECRAWLER):
            return False
        if (
            not self.structures(UnitTypeId.SPAWNINGPOOL).ready
            or not self.can_afford(UnitTypeId.SPORECRAWLER)
            or not self.townhalls.ready
            or not self.workers
        ):
            return False
        max_spores_per_base = 2
        defense_radius = 10
        target_th = None
        for th in self.townhalls.ready:
            nearby_spores = self.structures(UnitTypeId.SPORECRAWLER).closer_than(defense_radius, th.position)
            if nearby_spores.amount < max_spores_per_base:
                target_th = th
                break
        if target_th is None:
            return False
        pos = target_th.position.towards(self.game_info.map_center, 7)
        return bool(await self.build(UnitTypeId.SPORECRAWLER, near=pos))

    async def morph_to_lair(self) -> bool:
        hatcheries = self.structures(UnitTypeId.HATCHERY).ready
        if not hatcheries or self.structures(UnitTypeId.LAIR).exists:
            return False
        if not self.can_afford(UnitTypeId.LAIR):
            return False
        hatch = hatcheries.closest_to(self.start_location) if self.start_location else hatcheries.first
        self.do(hatch.build(UnitTypeId.LAIR))
        return True

    async def morph_to_hive(self) -> bool:
        """Morph a ready Lair into Hive.  Replaces the old morph_to_greater_spire
        misuse as T3 gate — Greater Spire has its own action."""
        lairs = self.structures(UnitTypeId.LAIR).ready
        if not lairs or self.structures(UnitTypeId.HIVE).exists:
            return False
        if not self.can_afford(UnitTypeId.HIVE):
            return False
        self.do(lairs.first.build(UnitTypeId.HIVE))
        return True

    async def build_hydralisk_den(self) -> bool:
        if self.structures(UnitTypeId.HYDRALISKDEN).exists or not self.structures(UnitTypeId.LAIR).ready:
            return False
        if not self.can_afford(UnitTypeId.HYDRALISKDEN):
            return False
        pos = self.structures(UnitTypeId.LAIR).ready.first.position.towards(self.game_info.map_center, 5)
        return bool(await self.build(UnitTypeId.HYDRALISKDEN, near=pos))

    async def build_spire(self) -> bool:
        if self.structures(UnitTypeId.SPIRE).exists or self.structures(UnitTypeId.GREATERSPIRE).exists:
            return False
        if not self.structures(UnitTypeId.LAIR).ready or not self.can_afford(UnitTypeId.SPIRE):
            return False
        pos = self.structures(UnitTypeId.LAIR).ready.first.position.towards(self.game_info.map_center, 5)
        return bool(await self.build(UnitTypeId.SPIRE, near=pos))

    async def build_lurker_den(self) -> bool:
        if self.structures(UnitTypeId.LURKERDENMP).exists or not self.structures(UnitTypeId.LAIR).ready:
            return False
        if not self.can_afford(UnitTypeId.LURKERDENMP):
            return False
        pos = self.structures(UnitTypeId.LAIR).ready.first.position.towards(self.game_info.map_center, 5)
        return bool(await self.build(UnitTypeId.LURKERDENMP, near=pos))

    async def build_infestation_pit(self) -> bool:
        if self.structures(UnitTypeId.INFESTATIONPIT).exists or not self.structures(UnitTypeId.LAIR).ready:
            return False
        if not self.can_afford(UnitTypeId.INFESTATIONPIT):
            return False
        pos = self.structures(UnitTypeId.LAIR).ready.first.position.towards(self.game_info.map_center, 5)
        return bool(await self.build(UnitTypeId.INFESTATIONPIT, near=pos))

    async def build_greater_spire(self) -> bool:
        if self.structures(UnitTypeId.GREATERSPIRE).exists:
            return False
        if not self.structures(UnitTypeId.SPIRE).ready or not self.structures(UnitTypeId.HIVE).ready:
            return False
        if not self.can_afford(UnitTypeId.GREATERSPIRE):
            return False
        spire = self.structures(UnitTypeId.SPIRE).ready.first
        self.do(spire.build(UnitTypeId.GREATERSPIRE))
        return True

    async def build_ultralisk_cavern(self) -> bool:
        if self.structures(UnitTypeId.ULTRALISKCAVERN).exists or not self.structures(UnitTypeId.HIVE).ready:
            return False
        if not self.can_afford(UnitTypeId.ULTRALISKCAVERN):
            return False
        pos = self.structures(UnitTypeId.HIVE).ready.first.position.towards(self.game_info.map_center, 5)
        return bool(await self.build(UnitTypeId.ULTRALISKCAVERN, near=pos))

    # =========================================================================
    # UNIT PRODUCTION — Tier-grouped
    # =========================================================================

    def _available_larva(self):
        """Return larva not already assigned this step."""
        return self.units(UnitTypeId.LARVA).filter(lambda l: l.tag not in self.unit_tags_received_action)

    async def train_zergling(self, n: int = 3) -> bool:
        """Train zerglings — pure mass."""
        if not self.structures(UnitTypeId.SPAWNINGPOOL).ready:
            return False
        issued = False
        for _ in range(max(1, n)):
            larva = self._available_larva()
            if not larva or not self.can_afford(UnitTypeId.ZERGLING) or self.supply_left < 1:
                break
            self.do(larva.random.train(UnitTypeId.ZERGLING))
            issued = True
        return issued

    async def train_baneling(self, n: int = 3) -> bool:
        """Morph zerglings into banelings."""
        if not self.structures(UnitTypeId.BANELINGNEST).ready:
            return False
        issued = False
        for _ in range(max(1, n)):
            lings = self.units(UnitTypeId.ZERGLING).ready
            if not lings or not self.can_afford(UnitTypeId.BANELING):
                break
            self.do(lings.random.train(UnitTypeId.BANELING))
            issued = True
        return issued

    async def train_roach(self, n: int = 3) -> bool:
        if not self.structures(UnitTypeId.ROACHWARREN).ready:
            return False
        issued = False
        for _ in range(max(1, n)):
            larva = self._available_larva()
            if not larva or not self.can_afford(UnitTypeId.ROACH) or self.supply_left < 2:
                break
            self.do(larva.random.train(UnitTypeId.ROACH))
            issued = True
        return issued

    def _train_from_larva(self, unit: UnitTypeId, requires: UnitTypeId, n: int, supply: float) -> bool:
        """Train up to n of unit from larva, if a ready `requires` structure exists."""
        if not self.structures(requires).ready:
            return False
        issued = False
        for _ in range(max(1, n)):
            larva = self._available_larva()
            if not larva or not self.can_afford(unit) or self.supply_left < supply:
                break
            self.do(larva.random.train(unit))
            issued = True
        return issued

    def _morph_units(self, source: UnitTypeId, unit: UnitTypeId, requires: UnitTypeId, n: int) -> bool:
        """Morph up to n ready `source` units into unit, if a ready `requires` structure exists."""
        if not self.structures(requires).ready:
            return False
        issued = False
        for _ in range(max(1, n)):
            sources = self.units(source).ready.filter(lambda u: u.tag not in self.unit_tags_received_action)
            if not sources or not self.can_afford(unit):
                break
            self.do(sources.random.train(unit))
            issued = True
        return issued

    async def train_mutalisk(self, n: int = 2) -> bool:
        return self._train_from_larva(UnitTypeId.MUTALISK, UnitTypeId.SPIRE, n, supply=2)

    async def train_corruptor(self, n: int = 2) -> bool:
        return self._train_from_larva(UnitTypeId.CORRUPTOR, UnitTypeId.SPIRE, n, supply=2)

    async def train_hydralisk(self, n: int = 3) -> bool:
        return self._train_from_larva(UnitTypeId.HYDRALISK, UnitTypeId.HYDRALISKDEN, n, supply=2)

    async def train_ultralisk(self, n: int = 1) -> bool:
        return self._train_from_larva(UnitTypeId.ULTRALISK, UnitTypeId.ULTRALISKCAVERN, n, supply=6)

    async def train_infestor(self, n: int = 1) -> bool:
        return self._train_from_larva(UnitTypeId.INFESTOR, UnitTypeId.INFESTATIONPIT, n, supply=2)

    async def train_swarm_host(self, n: int = 1) -> bool:
        return self._train_from_larva(UnitTypeId.SWARMHOSTMP, UnitTypeId.INFESTATIONPIT, n, supply=3)

    async def train_viper(self, n: int = 1) -> bool:
        return self._train_from_larva(UnitTypeId.VIPER, UnitTypeId.HIVE, n, supply=3)

    async def train_brood_lord(self, n: int = 1) -> bool:
        """Morph corruptors into brood lords."""
        return self._morph_units(UnitTypeId.CORRUPTOR, UnitTypeId.BROODLORD, UnitTypeId.GREATERSPIRE, n)

    async def train_ravager(self, n: int = 2) -> bool:
        """Morph roaches into ravagers."""
        return self._morph_units(UnitTypeId.ROACH, UnitTypeId.RAVAGER, UnitTypeId.ROACHWARREN, n)

    async def train_lurker(self, n: int = 2) -> bool:
        """Morph hydralisk → lurker."""
        if not self.structures(UnitTypeId.LURKERDENMP).ready:
            return False
        issued = False
        for _ in range(max(1, n)):
            hydras = self.units(UnitTypeId.HYDRALISK).ready
            if not hydras or not self.can_afford(UnitTypeId.LURKERMP):
                break
            self.do(hydras.random.train(UnitTypeId.LURKERMP))
            issued = True
        return issued

    # =========================================================================
    # BUNDLED RESEARCH
    # =========================================================================

    async def research_pool_upgrades(self) -> bool:
        """Zergling speed (only upgrade managed here for now; add attack
        upgrades if evo chamber is separate)."""
        if not self.structures(UnitTypeId.SPAWNINGPOOL).ready:
            return False
        pool = self.structures(UnitTypeId.SPAWNINGPOOL).ready.first
        if (
            not self.already_pending_upgrade(UpgradeId.ZERGLINGMOVEMENTSPEED)
            and self.can_afford(UpgradeId.ZERGLINGMOVEMENTSPEED)
        ):
            self.do(pool.research(UpgradeId.ZERGLINGMOVEMENTSPEED))
            return True
        return False

    async def research_warren_upgrades(self) -> bool:
        """Roach speed, then burrow (at hive/lair townhall)."""
        issued = False
        if self.structures(UnitTypeId.ROACHWARREN).ready:
            warren = self.structures(UnitTypeId.ROACHWARREN).ready.first
            if (
                not self.already_pending_upgrade(UpgradeId.GLIALRECONSTITUTION)
                and self.can_afford(UpgradeId.GLIALRECONSTITUTION)
            ):
                self.do(warren.research(UpgradeId.GLIALRECONSTITUTION))
                issued = True
        if not issued and (self.structures(UnitTypeId.LAIR).ready or self.structures(UnitTypeId.HIVE).ready):
            th = self.townhalls.ready.first
            if (
                not self.already_pending_upgrade(UpgradeId.BURROW)
                and self.can_afford(UpgradeId.BURROW)
            ):
                self.do(th.research(UpgradeId.BURROW))
                issued = True
        return issued

    async def research_evo_upgrades(self) -> bool:
        """Ground upgrades from evolution chamber: armor L1→L2→L3, then melee L1→L2→L3."""
        if not self.structures(UnitTypeId.EVOLUTIONCHAMBER).ready:
            return False
        evo = self.structures(UnitTypeId.EVOLUTIONCHAMBER).ready.first
        upgrade_priority = [
            UpgradeId.ZERGGROUNDARMORSLEVEL1,
            UpgradeId.ZERGGROUNDARMORSLEVEL2,
            UpgradeId.ZERGGROUNDARMORSLEVEL3,
            UpgradeId.ZERGMELEEWEAPONSLEVEL1,
            UpgradeId.ZERGMELEEWEAPONSLEVEL2,
            UpgradeId.ZERGMELEEWEAPONSLEVEL3,
        ]
        for upgrade in upgrade_priority:
            if (
                not self.already_pending_upgrade(upgrade)
                and self.can_afford(upgrade)
            ):
                self.do(evo.research(upgrade))
                return True
        return False

    async def research_air_upgrades(self) -> bool:
        """Flyer attacks (spire), hydra range + speed (hydra den)."""
        issued = False
        if self.structures(UnitTypeId.SPIRE).ready:
            spire = self.structures(UnitTypeId.SPIRE).ready.first
            if (
                not self.already_pending_upgrade(UpgradeId.ZERGFLYERWEAPONSLEVEL1)
                and self.can_afford(UpgradeId.ZERGFLYERWEAPONSLEVEL1)
            ):
                self.do(spire.research(UpgradeId.ZERGFLYERWEAPONSLEVEL1))
                issued = True
        if not issued and self.structures(UnitTypeId.HYDRALISKDEN).ready:
            den = self.structures(UnitTypeId.HYDRALISKDEN).ready.first
            for upgrade in [UpgradeId.EVOLVEGROOVEDSPINES, UpgradeId.EVOLVEMUSCULARAUGMENTS]:
                if (
                    not self.already_pending_upgrade(upgrade)
                    and self.can_afford(upgrade)
                ):
                    self.do(den.research(upgrade))
                    issued = True
                    break
        return issued

    async def research_special(self) -> bool:
        """Neural parasite (infestation pit) and baneling speed (baneling nest)."""
        if self.structures(UnitTypeId.INFESTATIONPIT).ready:
            pit = self.structures(UnitTypeId.INFESTATIONPIT).ready.first
            if (
                not self.already_pending_upgrade(UpgradeId.NEURALPARASITE)
                and self.can_afford(UpgradeId.NEURALPARASITE)
            ):
                self.do(pit.research(UpgradeId.NEURALPARASITE))
                return True
        if self.structures(UnitTypeId.BANELINGNEST).ready:
            nest = self.structures(UnitTypeId.BANELINGNEST).ready.first
            if (
                not self.already_pending_upgrade(UpgradeId.CENTRIFICALHOOKS)
                and self.can_afford(UpgradeId.CENTRIFICALHOOKS)
            ):
                self.do(nest.research(UpgradeId.CENTRIFICALHOOKS))
                return True
        return False

    # =========================================================================
    # MILITARY
    # =========================================================================

    async def attack_move(self, aggression: float = 0.5, target=None, retreat_to=None) -> bool:
        """Issue attack commands to the whole army.

        aggression in [0, 1]:
          0.0 → require full _min_attack_units before moving out
          1.0 → attack with as few as 1 unit

        target: optional Point2 location to attack. If None, auto-detects:
          visible enemy units → enemy structures → last known start location.

        retreat_to: optional Point2 location to move to first, then attack enemies near it.
        """
        effective_min = max(1, round(self._min_attack_units * (1.0 - aggression)))
        army = self.units.of_type(set(self.army_units)).ready
        if not army or len(army) < effective_min:
            return False

        if target is None:
            reference_point = retreat_to if retreat_to is not None else army.center
            if self.enemy_units:
                has_anti_air = any(u.can_attack_air for u in army)
                if has_anti_air:
                    target_unit = self.enemy_units.closest_to(reference_point)
                else:
                    ground_enemies = self.enemy_units.filter(lambda u: not u.is_flying)
                    target_unit = ground_enemies.closest_to(reference_point) if ground_enemies else None
                if target_unit is not None:
                    target = target_unit.position

            if target is None and self.enemy_structures:
                townhall_types = {
                    UnitTypeId.HATCHERY, UnitTypeId.LAIR, UnitTypeId.HIVE,
                    UnitTypeId.NEXUS, UnitTypeId.COMMANDCENTER,
                    UnitTypeId.ORBITALCOMMAND, UnitTypeId.PLANETARYFORTRESS,
                }
                key_targets = self.enemy_structures.of_type(townhall_types)
                target = (key_targets.first if key_targets else self.enemy_structures.first).position
            if target is None and self.enemy_start_locations:
                target = self.enemy_start_locations[0]
            if target is None:
                return False

        if retreat_to is not None and target is None:
            for unit in army:
                self.do(unit.move(retreat_to))
            return True

        # Check for flying enemies near target - ground-only units shouldn't attack them
        attack_target = target
        if self.enemy_units and target is not None:
            enemies_near_target = self.enemy_units.closer_than(10, target)
            flying_near_target = enemies_near_target.filter(lambda u: u.is_flying)
            ground_near_target = enemies_near_target.filter(lambda u: not u.is_flying)

            # If there are ground enemies, prioritize them for ground armies
            if ground_near_target:
                attack_target = ground_near_target.closest_to(army.center).position
            elif flying_near_target and target:
                # Only attack flying if we have anti-air units
                has_anti_air = any(u.can_attack_air for u in army)
                if not has_anti_air:
                    # No anti-air, attack a structure instead or just move nearby
                    if self.enemy_structures:
                        attack_target = self.enemy_structures.closest_to(army.center).position
                    else:
                        attack_target = target  # fallback to original target
                # If has anti-air, proceed to attack flying target

        for unit in army:
            # Skip units that can't attack air if target has flying units nearby
            if attack_target and self.enemy_units:
                enemies_near_attack = self.enemy_units.closer_than(5, attack_target)
                flying_near = enemies_near_attack.filter(lambda u: u.is_flying)
                if flying_near and not unit.can_attack_air:
                    # This unit can't attack air, skip or attack ground instead
                    ground_near = enemies_near_attack.filter(lambda u: not u.is_flying)
                    if ground_near:
                        self.do(unit.attack(ground_near.closest_to(unit).position))
                    continue
            self.do(unit.attack(attack_target if attack_target else target))
        return True

    async def _attack_phase1(self) -> bool:
        """Phase 1 attack: target all known enemy bases, hybrid approach.

        Priority: visible enemies > structures > start locations.
        If no enemy info visible, attack closest start location.
        """
        army = self.units.of_type(set(self.army_units)).ready
        if not army or len(army) < self._min_attack_units:
            return False

        if self.enemy_units:
            has_anti_air = any(u.can_attack_air for u in army)
            if has_anti_air:
                target_unit = self.enemy_units.closest_to(army.center)
            else:
                ground_enemies = self.enemy_units.filter(lambda u: not u.is_flying)
                target_unit = ground_enemies.closest_to(army.center) if ground_enemies else None

            if target_unit is not None:
                attack_position = target_unit.position
                for unit in army:
                    self.do(unit.attack(attack_position))
                return True

        if self.enemy_structures:
            townhall_types = {
                UnitTypeId.HATCHERY, UnitTypeId.LAIR, UnitTypeId.HIVE,
                UnitTypeId.NEXUS, UnitTypeId.COMMANDCENTER,
                UnitTypeId.ORBITALCOMMAND, UnitTypeId.PLANETARYFORTRESS,
            }
            key_structures = list(self.enemy_structures.of_type(townhall_types))
            other_structures = list(self.enemy_structures.filter(lambda u: u.type_id not in townhall_types))

            all_targets = []
            all_targets.extend(s.position for s in key_structures)
            all_targets.extend(s.position for s in other_structures)

            if all_targets:
                attack_position = army.center.closest(Point2(all_targets))
                for unit in army:
                    self.do(unit.attack(attack_position))
                return True

        if self.enemy_start_locations:
            attack_position = army.center.closest(self.enemy_start_locations)
            for unit in army:
                self.do(unit.attack(attack_position))
            return True

        return False

    async def defend_base(self, aggression: float = 0.5) -> bool:
        """Rally army to intercept near-base threats.

        aggression in [0, 1]:
          0.0 → only defend when enemies are very close (tight radius)
          1.0 → pre-emptively intercept at a wider radius
        """
        effective_radius = self._attack_defend_radius * (0.5 + aggression * 0.5)
        army = self.units.of_type(set(self.army_units)).ready
        if not army:
            return False

        base_pos = self.townhalls.center if self.townhalls else self.start_location
        if base_pos is None:
            return False

        if self.enemy_units:
            nearby = self.enemy_units.closer_than(effective_radius, base_pos)

            if nearby:
                flying_enemies = nearby.filter(lambda u: u.is_flying)
                ground_enemies = nearby.filter(lambda u: not u.is_flying)

                for unit in army:
                    target = None

                    if unit.can_attack_air and flying_enemies:
                        target = flying_enemies.closest_to(unit)
                    elif ground_enemies:
                        target = ground_enemies.closest_to(unit)

                    if target:
                        self.do(unit.attack(target))

                return True

        # No enemy nearby — action had no meaningful effect
        return False

    async def harass_economy(self, max_units: int = 8) -> bool:
        harassers = self.units(UnitTypeId.ZERGLING).ready
        if not harassers:
            harassers = self.units(UnitTypeId.MUTALISK).ready
        if not harassers:
            return False

        # Primary: visible enemy workers
        enemy_workers = self.enemy_units.of_type(set(self.worker_types))
        if enemy_workers:
            target = enemy_workers.closest_to(harassers.center).position
        # Secondary: mineral fields near known enemy base (harassers will auto-attack workers on arrival)
        elif self.enemy_start_locations:
            base = self.enemy_start_locations[0]
            nearby_minerals = self.mineral_field.closer_than(15, base)
            target = nearby_minerals.center if nearby_minerals else base
        else:
            return False

        for unit in list(harassers)[: min(int(max_units), harassers.amount)]:
            self.do(unit.attack(target))
        return True

    async def scout(self) -> bool:
        """Send an idle zergling (or overlord) to an unexplored expansion."""
        unexplored = [
            p for p in self.expansion_locations
            if self.state.visibility[int(p.x), int(p.y)] == 0
        ]
        if not unexplored:
            return False

        scouts = self.units(UnitTypeId.ZERGLING).idle
        if not scouts:
            scouts = self.units(UnitTypeId.OVERLORD).idle
        if not scouts:
            return False

        target = min(unexplored, key=lambda p: scouts.center.distance_to(p))
        self.do(scouts.random.move(target))
        return True

    # =========================================================================
    # SPELLS — scripted, like the rest of the micro
    # =========================================================================

    async def cast_spells(self) -> int:
        """Cast the spells of the units whose worth is in them. Runs every step,
        whatever the action; returns how many casts it ordered.

        - Ravager: Corrosive Bile at the closest enemy in range, every 7 s.
        - Infestor: Fungal Growth where it hits the most enemies, 3 at least.
        - Swarm Host: Spawn Locusts at the closest enemy within 25, every 43 s.
        - Viper: Parasitic Bomb on clumped air units, else Blinding Cloud on clumped
          ground units, else Consume one of our structures to refill its energy when
          no enemy is near.
        """
        now = self.time
        ready = lambda unit: self._spell_ready_at.get(unit.tag, 0.0) <= now
        casts = 0

        def cast(unit: Unit, ability: AbilityId, target, cooldown: float):
            nonlocal casts
            self.do(unit(ability, target))
            self._spell_ready_at[unit.tag] = now + cooldown
            casts += 1

        enemies = self.enemy_units.filter(lambda u: not u.is_hallucination)
        ground = enemies.filter(lambda u: not u.is_flying)
        air = enemies.filter(lambda u: u.is_flying)

        def best_clump(units: Units, near: Unit, reach: float, radius: float):
            """(unit, how many units within radius of it) for the unit within reach
            of near that has the most units around it."""
            best, count = None, 0
            for candidate in units.closer_than(reach, near):
                around = units.closer_than(radius, candidate).amount
                if around > count:
                    best, count = candidate, around
            return best, count

        for ravager in self.units(UnitTypeId.RAVAGER).ready:
            targets = (ground | self.enemy_structures).closer_than(BILE_RANGE, ravager)
            if targets and ready(ravager):
                cast(ravager, AbilityId.EFFECT_CORROSIVEBILE, targets.closest_to(ravager).position, BILE_COOLDOWN)

        # Where each area spell went this step, so that two casters don't stack the same
        # spell on one spot. Different spells on one clump are fine.
        hit: dict[AbilityId, list[Point2]] = {}

        def fresh(spell: AbilityId, target: Unit, radius: float) -> bool:
            spots = hit.setdefault(spell, [])
            if any(target.distance_to(p) <= radius for p in spots):
                return False
            spots.append(target.position)
            return True

        for infestor in self.units(UnitTypeId.INFESTOR).ready:
            if infestor.energy < FUNGAL_ENERGY or not ready(infestor):
                continue
            target, count = best_clump(enemies, infestor, FUNGAL_RANGE, FUNGAL_RADIUS)
            if target is not None and count >= 3 and fresh(AbilityId.FUNGALGROWTH_FUNGALGROWTH, target, FUNGAL_RADIUS):
                cast(infestor, AbilityId.FUNGALGROWTH_FUNGALGROWTH, target.position, 1.0)

        for host in self.units(UnitTypeId.SWARMHOSTMP).ready:
            targets = (enemies | self.enemy_structures).closer_than(LOCUST_REACH, host)
            if targets and ready(host):
                cast(host, AbilityId.EFFECT_SPAWNLOCUSTS, targets.closest_to(host).position, LOCUST_COOLDOWN)

        for viper in self.units(UnitTypeId.VIPER).ready:
            if not ready(viper):
                continue
            if viper.energy >= PARASITIC_BOMB_ENERGY:
                target, count = best_clump(air, viper, PARASITIC_BOMB_RANGE, PARASITIC_BOMB_RADIUS)
                spell = AbilityId.PARASITICBOMB_PARASITICBOMB
                if target is not None and count >= 3 and fresh(spell, target, PARASITIC_BOMB_RADIUS):
                    cast(viper, AbilityId.PARASITICBOMB_PARASITICBOMB, target, 1.0)
                    continue
            if viper.energy >= BLINDING_CLOUD_ENERGY:
                target, count = best_clump(ground, viper, BLINDING_CLOUD_RANGE, BLINDING_CLOUD_RADIUS)
                spell = AbilityId.BLINDINGCLOUD_BLINDINGCLOUD
                if target is not None and count >= 4 and fresh(spell, target, BLINDING_CLOUD_RADIUS):
                    cast(viper, AbilityId.BLINDINGCLOUD_BLINDINGCLOUD, target.position, 1.0)
                    continue
            if viper.energy < CONSUME_BELOW_ENERGY and not enemies.closer_than(15, viper):
                food = self.structures.ready.filter(lambda b: b.health >= CONSUME_MIN_HEALTH)
                if food:
                    cast(viper, AbilityId.VIPERCONSUMESTRUCTURE_VIPERCONSUME, food.closest_to(viper), CONSUME_COOLDOWN)

        self._cumulative_stats["spells_cast"] += casts
        return casts

    async def build_overseer(self) -> bool:
        if not self.can_afford(UnitTypeId.OVERSEER):
            return False
        if not self.structures(UnitTypeId.LAIR).ready and not self.structures(UnitTypeId.HIVE).ready:
            return False
        overlords = self.units(UnitTypeId.OVERLORD).idle
        if not overlords:
            return False
        self.do(overlords.first(AbilityId.MORPH_OVERSEER))
        return True

    # =========================================================================
    # REWARD / METRICS
    # =========================================================================
    #
    # The step reward has two parts (_shaped_reward), both multiplied by the curriculum
    # stage's shaping_scale; StarAgent.on_end adds the win/loss reward to a game's last
    # step, unscaled.
    #
    # Progress shaping, Φ(next) - Φ(this), where the potential Φ (_potential) scores
    # working drones, bases, army value, tech, base safety, spending and supply. A game's
    # shaping adds up to Φ(end) - Φ(start), which the sum of the weights (4.75) bounds,
    # and nothing is paid back at the end: a won game keeps what it built. The result
    # (agent.WIN_REWARD and the rest, +-10) outweighs all of it.
    #
    # The trade reward (_trade_reward): the resources destroyed minus those lost in the
    # step, scaled and lightly clipped. It is linear in the trade, so the last fight of a
    # game counts as much as the first.

    def _collect_metrics(self) -> dict[str, float]:
        """This step's numbers, for the reward (_potential_terms, _trade_reward) and for
        the per-game averages of get_performance_metrics.

        The reward reads game values only: python-sc2 counts a unit ordered this step in
        supply_used at once, but the game shows it from the next observation, so a step's
        reward is what its action changed."""
        score = self.state.score
        army_count = sum(self.units(u).amount for u in self.army_units)

        if self.structures(UnitTypeId.HIVE).ready:
            tech_level = 2.0
        elif self.structures(UnitTypeId.LAIR).ready:
            tech_level = 1.0
        else:
            tech_level = 0.0

        # Each enemy combat unit near any of our townhalls counts once, however many
        # townhalls it is near.
        enemy_near_base = 0.0
        if self.townhalls and self.enemy_units:
            radius = self._attack_defend_radius
            enemy_near_base = float(sum(
                1 for u in self.enemy_units
                if u.type_id not in _NON_THREATS and self.townhalls.closest_distance_to(u) < radius
            ))

        supply_blocked = (
            self.supply_left <= 0 and self.supply_cap < 200
            and self.already_pending(UnitTypeId.OVERLORD) == 0
        )

        return {
            # Per-game averages (get_performance_metrics).
            "workers": float(self.workers.amount),
            "army": float(army_count),
            "minerals": float(self.minerals),
            "gas": float(self.vespene),
            "hatcheries": float(self.townhalls.amount),     # also the townhall term
            "supply_used": float(self.supply_used),
            "supply_cap": float(self.supply_cap),
            "structures": float(self.structures.amount),
            "queen_count": float(self.units(UnitTypeId.QUEEN).ready.amount),
            # Smoothed mineral income, which get_observation updates each step.
            "income_rate": self._income_ema / INCOME_NORM,
            "tech_level": tech_level,           # also the tech term
            # The reward. Worker supply counts drones in eggs from the step they are
            # ordered in; idle drones don't count as working.
            "worker_supply": float(score.food_used_economy),
            "idle_workers": float(self.workers.idle.amount),
            # Resources in army units alive or in production, morphs included, and in
            # upgrades researched.
            "army_value": float(
                score.used_minerals_army + score.used_vespene_army
                + score.used_minerals_upgrade + score.used_vespene_upgrade
            ),
            "bank": float(self.minerals + self.vespene),
            "supply_blocked": 1.0 if supply_blocked else 0.0,
            "enemy_near_base": enemy_near_base,
            "value_killed": _score_total(score, "killed"),
            "value_killed_economy": float(score.killed_minerals_economy + score.killed_vespene_economy),
            "value_lost": _lost_value(score),
            # Of which our own doing: exploded banelings, cancelled buildings and our own
            # units attacked. For the per-game statistics only.
            "friendly_fire": _score_total(score, "friendly_fire"),
        }

    def _potential_terms(self, metrics: dict[str, float]) -> dict[str, float]:
        """The terms of the potential Φ (_potential), each from 0 to 1."""
        townhalls = min(metrics["hatcheries"], TOWNHALL_CAP) / TOWNHALL_CAP
        threat = min(metrics["enemy_near_base"], THREAT_CAP) / THREAT_CAP
        working = max(0.0, metrics["worker_supply"] - metrics["idle_workers"])
        return {
            "workers": min(working, WORKER_CAP) / WORKER_CAP,
            "townhalls": townhalls,
            "army": min(metrics["army_value"], ARMY_VALUE_CAP) / ARMY_VALUE_CAP,
            "tech": min(metrics["tech_level"], 2.0) / 2.0,
            # Safety scales with the bases there are to keep safe, so losing an attacked
            # base never raises it.
            "base_safety": townhalls * (1.0 - threat),
            "spending": 1.0 - min(metrics["bank"], BANK_CAP) / BANK_CAP,
            "supply": 1.0 - metrics["supply_blocked"],
        }

    def _potential(self, metrics: dict[str, float]) -> float:
        """Φ, how well the game is going apart from fights: the weighted sum of
        _potential_terms."""
        weights = self._reward_weights
        return sum(weights[name] * term for name, term in self._potential_terms(metrics).items())

    def _trade_reward(self, prev: dict[str, float], current: dict[str, float]) -> float:
        """The trade reward of a step: the resources (minerals plus gas) of the units and
        structures we destroyed in it, workers and townhalls with ECONOMY_KILL_BONUS extra,
        minus those we lost, over TRADE_SCALE, clipped and weighted.

        Our army losses also lower Φ's army term, so kills earn that much again: an even
        army trade nets nothing, and holding the army back is no better than fighting."""
        killed = current["value_killed"] - prev["value_killed"]
        killed_economy = current["value_killed_economy"] - prev["value_killed_economy"]
        lost = current["value_lost"] - prev["value_lost"]
        trade = (killed + ECONOMY_KILL_BONUS * killed_economy - lost) / TRADE_SCALE
        trade = self._reward_weights["trade"] * max(-TRADE_STEP_CLIP, min(TRADE_STEP_CLIP, trade))
        army_offset = self._reward_weights["army"] / ARMY_VALUE_CAP
        return trade + army_offset * min(killed, ARMY_VALUE_CAP * TRADE_STEP_CLIP)

    def _shaped_reward(self, prev: dict[str, float], current: dict[str, float]) -> float:
        """The shaped reward of one step, from the metrics (_collect_metrics) of its
        observation and of the next one: Φ(current) - Φ(prev) plus the trade reward,
        clipped to [-3, 3], which no real step reaches. It depends only on its arguments,
        so tools/reward_probe.py can score made-up steps."""
        shaping = self._potential(current) - self._potential(prev)
        return float(max(-3.0, min(3.0, shaping + self._trade_reward(prev, current))))

    def _compute_step_reward(self) -> float:
        """The shaped reward of the step this observation ends, which is the step before it;
        0 for the first observation of a game, which ends none. Call it once per
        observation: it also keeps the per-game statistics."""
        current = self._collect_metrics()
        self._update_performance_accumulator(current)
        self._sync_cumulative_score_fallback()
        prev, self._prev_metrics = self._prev_metrics, current
        if prev is None:
            return 0.0
        return self._shaped_reward(prev, current)

    def final_potential(self) -> float:
        """Φ of the game's last observation, for the per-game statistics; 0 before any."""
        if self._prev_metrics is None:
            return 0.0
        return self._potential(self._prev_metrics)

    def _sync_cumulative_score_fallback(self):
        score = self.state.score
        current_score_totals = {
            "enemy_units_killed_value": float(score.killed_value_units),
            "enemy_structures_destroyed_value": float(score.killed_value_structures),
            "units_lost_value": _lost_value(score, ("army", "economy")),
            "structures_lost_value": _lost_value(score, ("technology",)),
        }
        if self._prev_score_cumulative is None:
            self._prev_score_cumulative = current_score_totals
            return
        for key, total in current_score_totals.items():
            prev_total = float(self._prev_score_cumulative.get(key, 0.0))
            delta = max(0.0, total - prev_total)
            self._cumulative_stats[key] = float(self._cumulative_stats.get(key, 0.0)) + delta
        self._prev_score_cumulative = current_score_totals

    # =========================================================================
    # LOGGING / PERFORMANCE HELPERS  (unchanged)
    # =========================================================================

    def _log_step(self, iteration: int, action: int, succeeded: bool, reward: float):
        if self._log_level < 1:
            return
        print(f"[Scaffold] iter={iteration} action={action} ok={succeeded} r={reward:.4f}")

    def _log_episode_end(self, result, metrics: dict):
        if self._log_level < 1:
            return
        print(
            f"[Scaffold] episode ended result={result.name} "
            f"minerals={metrics['minerals']:.0f} gas={metrics['gas']:.0f} "
            f"workers={metrics['workers']:.0f} army={metrics['army']:.0f}"
        )

    def _log_train(self, total_loss: float, rl_loss: float, critic_loss: float):
        if self._log_level < 2:
            return
        print(f"[Scaffold] train loss: total={total_loss:.4f} rl={rl_loss:.4f} critic={critic_loss:.4f}")

    def _log_entropy(self, entropy: float):
        if self._log_level < 2:
            return
        print(f"[Scaffold] entropy: {entropy:.4f}")

    def _get_under_saturated_extractor(self):
        ready = self.structures(UnitTypeId.EXTRACTOR).ready
        if not ready:
            return None
        candidates = [
            (int(getattr(e, "assigned_harvesters", 0)), e)
            for e in ready
            if int(getattr(e, "assigned_harvesters", 0)) < max(1, int(getattr(e, "ideal_harvesters", 3)))
        ]
        if not candidates:
            return None
        return sorted(candidates, key=lambda p: p[0])[0][1]

    def get_performance_metrics(self) -> dict:
        self._sync_cumulative_score_fallback()
        score = self.state.score

        averages = (
            {key: total / self._perf_steps for key, total in self._perf_accum.items()}
            if self._perf_steps > 0
            else {key: 0.0 for key in self._perf_accum}
        )

        units_lost = _lost_value(score, ("army", "economy"))
        structures_lost = _lost_value(score, ("technology",))
        return {
            "economic": {
                "mineral_collection_efficiency": score.collected_minerals / max(score.spent_minerals, 1),
                "vespene_collection_efficiency": score.collected_vespene / max(score.spent_vespene, 1),
                "idle_worker_time": score.idle_worker_time,
                "idle_production_time": score.idle_production_time,
            },
            "military": {
                "total_damage_dealt": score.total_damage_dealt_life + score.total_damage_dealt_shields,
                "total_damage_taken": score.total_damage_taken_life + score.total_damage_taken_shields,
                "damage_ratio": (score.total_damage_dealt_life + score.total_damage_dealt_shields)
                                / max(score.total_damage_taken_life + score.total_damage_taken_shields, 1),
                "kill_value_ratio": score.killed_value_units / max(units_lost, 1),
            },
            "resources": {
                "total_resources_collected": score.collected_minerals + score.collected_vespene,
                "total_resources_spent": score.spent_minerals + score.spent_vespene,
                "resource_spending_rate": (score.spent_minerals + score.spent_vespene)
                                          / max(score.collected_minerals + score.collected_vespene, 1),
            },
            "production": {
                "total_unit_value": score.total_value_units,
                "total_structure_value": score.total_value_structures,
                "total_value_created": score.total_value_units + score.total_value_structures,
                "value_lost_units": units_lost,
                "value_lost_structures": structures_lost,
                "net_value_retained": (
                    (score.total_value_units + score.total_value_structures) - (units_lost + structures_lost)
                ),
            },
            "composition": {
                "workers": self.workers.amount,
                "army_count": self.units.amount - self.workers.amount,
                "structure_count": self.structures.amount,
                "supply_army": self.supply_army,
                "supply_workers": self.supply_workers,
                "supply_economy": score.food_used_economy,
                "supply_technology": score.food_used_technology,
            },
            "averages": averages,
            "game_time": self.time,
            "cumulative": self._cumulative_stats.copy(),
        }

    # =========================================================================
    # EVENT HOOKS  (unchanged)
    # =========================================================================

    async def on_unit_created(self, unit: Unit):
        await super().on_unit_created(unit)
        if unit.type_id in self.worker_types:
            self._cumulative_stats["workers_created"] += 1
        elif unit.type_id in self.army_units:
            self._cumulative_stats["army_units_created"] += 1

    async def on_building_construction_complete(self, unit: Unit):
        await super().on_building_construction_complete(unit)
        if unit.type_id in self.structure_types:
            self._cumulative_stats["structures_built"] += 1

    async def on_unit_destroyed(self, unit_tag: int):
        await super().on_unit_destroyed(unit_tag)
        unit_map = getattr(self, "_all_units_previous_map", None)
        if unit_map is None:
            return
        unit = unit_map.get(unit_tag)
        if not unit:
            return
        if unit.is_enemy:
            if unit.type_id in self.army_units or unit.type_id in self.worker_types:
                self._cumulative_stats["enemy_units_killed"] += 1
            elif unit.type_id in self.structure_types:
                self._cumulative_stats["enemy_structures_destroyed"] += 1
        elif unit.is_mine:
            if unit.type_id in self.army_units or unit.type_id in self.worker_types:
                self._cumulative_stats["units_lost"] += 1
            elif unit.type_id in self.structure_types:
                self._cumulative_stats["structures_lost"] += 1

    def _reset_performance_accumulator(self):
        self._perf_accum = {
            "workers": 0.0, "army": 0.0, "minerals": 0.0, "gas": 0.0,
            "hatcheries": 0.0, "supply_used": 0.0, "supply_cap": 0.0,
            "structures": 0.0, "queen_count": 0.0, "income_rate": 0.0,
            "tech_level": 0.0,
        }
        self._perf_steps = 0

    def _update_performance_accumulator(self, metrics: dict):
        if not hasattr(self, "_perf_accum"):
            self._reset_performance_accumulator()
        for key in self._perf_accum:
            self._perf_accum[key] += float(metrics.get(key, 0.0))
        self._perf_steps += 1

    def reset_cumulative_stats(self):
        self._spell_ready_at = {}
        self._cumulative_stats = {
            "workers_created": 0, "army_units_created": 0, "structures_built": 0,
            "enemy_units_killed": 0, "enemy_structures_destroyed": 0,
            "units_lost": 0, "structures_lost": 0,
            "enemy_units_killed_value": 0.0, "enemy_structures_destroyed_value": 0.0,
            "units_lost_value": 0.0, "structures_lost_value": 0.0, "spells_cast": 0,
        }
        self._reset_performance_accumulator()
        self._prev_metrics            = None
        self._prev_score_cumulative   = None
        self._income_ema              = 0.0
        self._income_prev             = None
