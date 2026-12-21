"""The arch5 action API: raw commands shared by the policy, the teacher scripts and the
recorder.

A step issues up to MAX_COMMANDS commands. A command is one ability from ABILITIES,
the own units that perform it, a target and whether it queues:

    Command(AbilityId.LARVATRAIN_ZERGLING, units=(larva_a.tag, larva_b.tag))
    Command(AbilityId.ATTACK, units=army_tags, target=Point2((80.0, 42.5)))
    Command(AbilityId.ZERGBUILD_EXTRACTOR, units=(drone.tag,), target=geyser.tag)

Targets come in three kinds (Target): none, a map point, or an entity token. Every
point ability also accepts a token, meaning "at that unit's position". Points go
through MapGrid, a 64x64 grid over the playable area with 4x4 sub-cells inside each
cell, so a teacher's point has the same precision as the policy's.

ABILITIES is frozen: recordings store indices into it. It matches SC2 4.10, the version
AI Arena runs (newer abilities such as microbial shroud are not in that game). New abilities are appended
and ACTION_API_VERSION goes up; nothing is reordered or removed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from sc2.game_data import GameData
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

ACTION_API_VERSION = 1
# K: the most commands in one decision step. Measured over 61,241 teacher steps (Dec
# 2026): 82% send none, 15% one, and none more than 5. The decoder stops at END_STEP,
# so K is only a cap; 16 leaves room for finer micro in RL.
MAX_COMMANDS = 16
GRID_SIZE = 64              # cells per side of the point grid
SUB_SIZE = 4                # sub-cells per side of a cell
FINE_SIZE = GRID_SIZE * SUB_SIZE


class Target(IntEnum):
    NONE = 0     # no target
    POINT = 1    # a map point; a token means that unit's position
    UNIT = 2     # an entity token only
    ANY = 3      # a map point, or an entity token as a real unit target (attack it, follow it)


class TargetKind(IntEnum):
    """What a command's target actually is, as recorded."""
    NONE = 0
    TOKEN = 1
    POINT = 2


@dataclass(frozen=True)
class AbilitySpec:
    ability: AbilityId | None    # None only for END_STEP
    target: Target
    kind: str                    # order, train, morph, build, research, spell
    builds: UnitTypeId | None = None   # the structure a build places (for snapping)


def _spec(name: str, target: Target, kind: str, builds: UnitTypeId | None = None) -> AbilitySpec:
    return AbilitySpec(AbilityId[name], target, kind, builds)


N, P, U, A = Target.NONE, Target.POINT, Target.UNIT, Target.ANY
_U = UnitTypeId

# Index 0 ends the step. The rest is in a fixed order: append only.
ABILITIES: tuple[AbilitySpec, ...] = (
    AbilitySpec(None, N, "end"),
    # Generic orders (game-wide ability ids that cover every unit type)
    _spec("ATTACK", A, "order"),
    _spec("MOVE", A, "order"),
    _spec("PATROL", P, "order"),
    _spec("HOLDPOSITION", N, "order"),
    _spec("STOP", N, "order"),
    _spec("SMART", A, "order"),
    _spec("HARVEST_GATHER", U, "order"),
    _spec("HARVEST_RETURN", N, "order"),
    _spec("RALLY_UNITS", A, "order"),
    _spec("RALLY_WORKERS", A, "order"),
    _spec("BURROWDOWN", N, "order"),
    _spec("BURROWUP", N, "order"),
    _spec("MORPH_ROOT", P, "order"),
    _spec("MORPH_UPROOT", N, "order"),
    _spec("LOAD", U, "order"),
    _spec("UNLOADALL", N, "order"),
    _spec("UNLOADALLAT", A, "order"),
    _spec("BEHAVIOR_GENERATECREEPON", N, "order"),
    _spec("BEHAVIOR_GENERATECREEPOFF", N, "order"),
    _spec("BEHAVIOR_HOLDFIREON", N, "order"),
    _spec("BEHAVIOR_HOLDFIREOFF", N, "order"),
    _spec("CANCEL", N, "order"),
    _spec("CANCEL_LAST", N, "order"),
    # Training: one unit per selected larva (or hatchery, for queens)
    _spec("LARVATRAIN_DRONE", N, "train"),
    _spec("LARVATRAIN_OVERLORD", N, "train"),
    _spec("LARVATRAIN_ZERGLING", N, "train"),
    _spec("LARVATRAIN_ROACH", N, "train"),
    _spec("LARVATRAIN_HYDRALISK", N, "train"),
    _spec("LARVATRAIN_INFESTOR", N, "train"),
    _spec("TRAIN_SWARMHOST", N, "train"),
    _spec("LARVATRAIN_MUTALISK", N, "train"),
    _spec("LARVATRAIN_CORRUPTOR", N, "train"),
    _spec("LARVATRAIN_VIPER", N, "train"),
    _spec("LARVATRAIN_ULTRALISK", N, "train"),
    _spec("TRAINQUEEN_QUEEN", N, "train"),
    # Unit morphs
    _spec("MORPHZERGLINGTOBANELING_BANELING", N, "morph"),
    _spec("MORPHTORAVAGER_RAVAGER", N, "morph"),
    _spec("MORPH_LURKER", N, "morph"),
    _spec("MORPHTOBROODLORD_BROODLORD", N, "morph"),
    _spec("MORPH_OVERSEER", N, "morph"),
    _spec("MORPH_OVERLORDTRANSPORT", N, "morph"),
    _spec("MORPH_OVERSIGHTMODE", N, "morph"),
    _spec("MORPH_OVERSEERMODE", N, "morph"),
    # Structure morphs
    _spec("UPGRADETOLAIR_LAIR", N, "morph"),
    _spec("UPGRADETOHIVE_HIVE", N, "morph"),
    _spec("UPGRADETOGREATERSPIRE_GREATERSPIRE", N, "morph"),
    # Buildings (one drone each), creep tumors and nydus worms
    _spec("ZERGBUILD_HATCHERY", P, "build", _U.HATCHERY),
    _spec("ZERGBUILD_EXTRACTOR", U, "build", _U.EXTRACTOR),
    _spec("ZERGBUILD_SPAWNINGPOOL", P, "build", _U.SPAWNINGPOOL),
    _spec("ZERGBUILD_EVOLUTIONCHAMBER", P, "build", _U.EVOLUTIONCHAMBER),
    _spec("ZERGBUILD_ROACHWARREN", P, "build", _U.ROACHWARREN),
    _spec("ZERGBUILD_BANELINGNEST", P, "build", _U.BANELINGNEST),
    _spec("ZERGBUILD_HYDRALISKDEN", P, "build", _U.HYDRALISKDEN),
    _spec("BUILD_LURKERDEN", P, "build", _U.LURKERDENMP),
    _spec("ZERGBUILD_INFESTATIONPIT", P, "build", _U.INFESTATIONPIT),
    _spec("ZERGBUILD_SPIRE", P, "build", _U.SPIRE),
    _spec("ZERGBUILD_NYDUSNETWORK", P, "build", _U.NYDUSNETWORK),
    _spec("ZERGBUILD_ULTRALISKCAVERN", P, "build", _U.ULTRALISKCAVERN),
    _spec("ZERGBUILD_SPINECRAWLER", P, "build", _U.SPINECRAWLER),
    _spec("ZERGBUILD_SPORECRAWLER", P, "build", _U.SPORECRAWLER),
    _spec("BUILD_CREEPTUMOR", P, "build", _U.CREEPTUMOR),
    _spec("BUILD_NYDUSWORM", P, "build", _U.NYDUSCANAL),
    # Research (generic ids: the game picks the next level)
    _spec("RESEARCH_ZERGMELEEWEAPONS", N, "research"),
    _spec("RESEARCH_ZERGMISSILEWEAPONS", N, "research"),
    _spec("RESEARCH_ZERGGROUNDARMOR", N, "research"),
    _spec("RESEARCH_ZERGFLYERATTACK", N, "research"),
    _spec("RESEARCH_ZERGFLYERARMOR", N, "research"),
    _spec("RESEARCH_BURROW", N, "research"),
    _spec("RESEARCH_PNEUMATIZEDCARAPACE", N, "research"),
    _spec("RESEARCH_ZERGLINGMETABOLICBOOST", N, "research"),
    _spec("RESEARCH_ZERGLINGADRENALGLANDS", N, "research"),
    _spec("RESEARCH_GLIALREGENERATION", N, "research"),
    _spec("RESEARCH_TUNNELINGCLAWS", N, "research"),
    _spec("RESEARCH_CENTRIFUGALHOOKS", N, "research"),
    _spec("RESEARCH_GROOVEDSPINES", N, "research"),
    _spec("RESEARCH_MUSCULARAUGMENTS", N, "research"),
    _spec("HYDRALISKDENRESEARCH_RESEARCHFRENZY", N, "research"),
    _spec("LURKERDENRESEARCH_RESEARCHLURKERRANGE", N, "research"),
    _spec("RESEARCH_ADAPTIVETALONS", N, "research"),
    _spec("RESEARCH_NEURALPARASITE", N, "research"),
    _spec("RESEARCH_ANABOLICSYNTHESIS", N, "research"),
    _spec("RESEARCH_CHITINOUSPLATING", N, "research"),
    # Unit abilities
    _spec("EFFECT_INJECTLARVA", U, "spell"),
    _spec("TRANSFUSION_TRANSFUSION", U, "spell"),
    _spec("FUNGALGROWTH_FUNGALGROWTH", P, "spell"),
    _spec("NEURALPARASITE_NEURALPARASITE", U, "spell"),
    _spec("EFFECT_ABDUCT", U, "spell"),
    _spec("BLINDINGCLOUD_BLINDINGCLOUD", P, "spell"),
    _spec("PARASITICBOMB_PARASITICBOMB", U, "spell"),
    _spec("VIPERCONSUMESTRUCTURE_VIPERCONSUME", U, "spell"),
    _spec("EFFECT_CORROSIVEBILE", P, "spell"),
    _spec("CAUSTICSPRAY_CAUSTICSPRAY", U, "spell"),
    _spec("SPAWNCHANGELING_SPAWNCHANGELING", N, "spell"),
    _spec("CONTAMINATE_CONTAMINATE", U, "spell"),
    _spec("EFFECT_SPAWNLOCUSTS", P, "spell"),
    _spec("EFFECT_LOCUSTSWOOP", P, "spell"),
    _spec("EXPLODE_EXPLODE", N, "spell"),
)
del N, P, U, A, _U

END_STEP = 0
N_ABILITIES = len(ABILITIES)
ABILITY_INDEX: dict[AbilityId, int] = {
    spec.ability: i for i, spec in enumerate(ABILITIES) if spec.ability is not None
}
ABILITY_TARGETS = np.array([spec.target for spec in ABILITIES], dtype=np.int8)

# Specific ability ids the game reports (available abilities, unit orders) whose generic
# id is in ABILITIES. The game's own data has this too (remaps_to_ability_id) and wins
# when it is available (generic_index_map); this table is the fallback, and lets tests
# run without a game.
_GENERIC_BY_PREFIX: tuple[tuple[str, str], ...] = (
    ("BURROWDOWN_", "BURROWDOWN"),
    ("BURROWUP_", "BURROWUP"),
    ("HARVEST_GATHER_", "HARVEST_GATHER"),
    ("HARVEST_RETURN_", "HARVEST_RETURN"),
    ("LOAD_", "LOAD"),
    ("UNLOADALLAT_", "UNLOADALLAT"),
    ("UNLOADALL_", "UNLOADALL"),
    ("BUILD_CREEPTUMOR_", "BUILD_CREEPTUMOR"),
    ("BEHAVIOR_HOLDFIREON_", "BEHAVIOR_HOLDFIREON"),
    ("BEHAVIOR_HOLDFIREOFF_", "BEHAVIOR_HOLDFIREOFF"),
    ("RESEARCH_ZERGMELEEWEAPONSLEVEL", "RESEARCH_ZERGMELEEWEAPONS"),
    ("RESEARCH_ZERGMISSILEWEAPONSLEVEL", "RESEARCH_ZERGMISSILEWEAPONS"),
    ("RESEARCH_ZERGGROUNDARMORLEVEL", "RESEARCH_ZERGGROUNDARMOR"),
    ("RESEARCH_ZERGFLYERATTACKLEVEL", "RESEARCH_ZERGFLYERATTACK"),
    ("RESEARCH_ZERGFLYERARMORLEVEL", "RESEARCH_ZERGFLYERARMOR"),
)
_GENERIC_BY_NAME: dict[str, str] = {
    "ATTACK_ATTACK": "ATTACK",
    "SCAN_MOVE": "ATTACK",
    "MOVE_MOVE": "MOVE",
    "PATROL_PATROL": "PATROL",
    "HOLDPOSITION_HOLD": "HOLDPOSITION",
    "STOP_STOP": "STOP",
    "RALLY_HATCHERY_UNITS": "RALLY_UNITS",
    "RALLY_BUILDING": "RALLY_UNITS",
    "RALLY_HATCHERY_WORKERS": "RALLY_WORKERS",
    "SPINECRAWLERROOT_SPINECRAWLERROOT": "MORPH_ROOT",
    "SPORECRAWLERROOT_SPORECRAWLERROOT": "MORPH_ROOT",
    "SPINECRAWLERUPROOT_SPINECRAWLERUPROOT": "MORPH_UPROOT",
    "SPORECRAWLERUPROOT_SPORECRAWLERUPROOT": "MORPH_UPROOT",
    "CANCEL_BUILDINPROGRESS": "CANCEL",
    "CANCEL_QUEUE5": "CANCEL_LAST",
    "CANCEL_QUEUE1": "CANCEL_LAST",
    "CANCEL_QUEUECANCELTOSELECTION": "CANCEL_LAST",
}


def fallback_generic(ability: AbilityId) -> AbilityId:
    """The generic id of a specific ability id, from the name tables above."""
    name = ability.name
    if name in _GENERIC_BY_NAME:
        return AbilityId[_GENERIC_BY_NAME[name]]
    for prefix, generic in _GENERIC_BY_PREFIX:
        if name.startswith(prefix):
            return AbilityId[generic]
    if name.startswith("CANCEL_MORPH"):
        return AbilityId.CANCEL
    return ability


def generic_index_map(game_data: GameData | None = None) -> dict[int, int]:
    """Ability id value -> index in ABILITIES, for every id (specific or generic) that
    maps to an entry. Uses the game's remap table when game_data is given."""
    result: dict[int, int] = {}
    for ability in AbilityId:
        generic = fallback_generic(ability)
        if game_data is not None:
            data = game_data.abilities.get(ability.value)
            remap = getattr(getattr(data, "_proto", None), "remaps_to_ability_id", 0) if data else 0
            if remap:
                try:
                    generic = AbilityId(remap)
                except ValueError:
                    pass
        index = ABILITY_INDEX.get(generic, ABILITY_INDEX.get(ability))
        if index is not None:
            result[ability.value] = index
    return result


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

class InvalidCommand(ValueError):
    """A command the current state does not allow."""


@dataclass(frozen=True)
class Command:
    ability: AbilityId             # from ABILITIES
    units: tuple[int, ...]         # unit tags; must be in the current entity tokens
    target: int | Point2 | None = None   # an entity tag, a map point, or nothing; point abilities also take a tag
    queued: bool = False           # shift-queue after the current order


@dataclass(frozen=True)
class EncodedCommand:
    """A command as indices: what the network outputs and the recorder stores."""
    ability: int                   # index into ABILITIES
    units: tuple[int, ...]         # own-token slots, ascending
    target_kind: TargetKind
    target_token: int = -1         # token slot, for TargetKind.TOKEN
    cell: int = -1                 # grid cell, for TargetKind.POINT
    sub: int = -1                  # sub-cell, for TargetKind.POINT
    queued: bool = False


class MapGrid:
    """The 64x64 point grid over the playable area, with 4x4 sub-cells per cell.

    Cells and sub-cells are row-major from the bottom-left corner (y first), the same
    [y, x] layout as the spatial observation."""

    def __init__(self, x0: float, y0: float, width: float, height: float):
        if width <= 0 or height <= 0:
            raise ValueError("the playable area must have a positive size")
        self.x0: float = float(x0)
        self.y0: float = float(y0)
        self.width: float = float(width)
        self.height: float = float(height)

    @classmethod
    def from_game_info(cls, game_info) -> MapGrid:
        area = game_info.playable_area
        return cls(area.x, area.y, area.width, area.height)

    def fine(self, point: Point2 | tuple[float, float]) -> tuple[int, int]:
        """The (column, row) of the fine (sub-cell) grid that holds the point."""
        fx = int((point[0] - self.x0) / self.width * FINE_SIZE)
        fy = int((point[1] - self.y0) / self.height * FINE_SIZE)
        return min(max(fx, 0), FINE_SIZE - 1), min(max(fy, 0), FINE_SIZE - 1)

    def encode(self, point: Point2 | tuple[float, float]) -> tuple[int, int]:
        fx, fy = self.fine(point)
        cell = (fy // SUB_SIZE) * GRID_SIZE + fx // SUB_SIZE
        sub = (fy % SUB_SIZE) * SUB_SIZE + fx % SUB_SIZE
        return cell, sub

    def decode(self, cell: int, sub: int) -> Point2:
        """The centre of the sub-cell."""
        if not (0 <= cell < GRID_SIZE * GRID_SIZE and 0 <= sub < SUB_SIZE * SUB_SIZE):
            raise ValueError(f"cell {cell} or sub-cell {sub} is out of range")
        fx = (cell % GRID_SIZE) * SUB_SIZE + sub % SUB_SIZE
        fy = (cell // GRID_SIZE) * SUB_SIZE + sub // SUB_SIZE
        return Point2((
            self.x0 + (fx + 0.5) * self.width / FINE_SIZE,
            self.y0 + (fy + 0.5) * self.height / FINE_SIZE,
        ))

    def round(self, point: Point2 | tuple[float, float]) -> Point2:
        """The point as the grid can express it: the centre of its sub-cell."""
        return self.decode(*self.encode(point))


@dataclass
class StepContext:
    """What a step's commands are checked against.

    own_tags: tag per own-token slot (0 = empty slot); the policy selects among these.
    token_tags: tag per entity-token slot (0 = empty), own tokens first.
    available: per own-token slot, the ABILITIES indices that unit can use now.
    """
    grid: MapGrid
    own_tags: np.ndarray
    token_tags: np.ndarray
    available: list[frozenset[int]]
    own_slot: dict[int, int] = field(init=False)
    token_slot: dict[int, int] = field(init=False)

    def __post_init__(self):
        self.own_slot = {int(t): i for i, t in enumerate(self.own_tags) if t}
        self.token_slot = {int(t): i for i, t in enumerate(self.token_tags) if t}

    def ability_mask(self) -> np.ndarray:
        """Which abilities some own unit can use now (END_STEP always)."""
        mask = np.zeros(N_ABILITIES, dtype=bool)
        mask[END_STEP] = True
        for abilities in self.available:
            for index in abilities:
                mask[index] = True
        return mask

    def availability_bits(self) -> np.ndarray:
        """(own slots, N_ABILITIES) bools: which unit can use which ability."""
        bits = np.zeros((len(self.own_tags), N_ABILITIES), dtype=bool)
        for slot, abilities in enumerate(self.available):
            for index in abilities:
                bits[slot, index] = True
        return bits

    def can(self, ability: AbilityId, tag: int) -> bool:
        index = ABILITY_INDEX.get(ability)
        slot = self.own_slot.get(int(tag))
        return index is not None and slot is not None and index in self.available[slot]

    def encode(self, command: Command) -> EncodedCommand:
        """Check a command against this step and turn it into indices. Raises
        InvalidCommand with the reason when the step doesn't allow it."""
        index = ABILITY_INDEX.get(command.ability)
        if index is None:
            raise InvalidCommand(f"{command.ability!r} is not in the action table")
        spec = ABILITIES[index]
        if not command.units:
            raise InvalidCommand(f"{command.ability.name}: no units selected")
        if spec.kind == "build" and len(command.units) != 1:
            raise InvalidCommand(f"{command.ability.name}: a build takes exactly one unit")
        slots = []
        for tag in command.units:
            slot = self.own_slot.get(int(tag))
            if slot is None:
                raise InvalidCommand(f"{command.ability.name}: unit {tag} is not an own token this step")
            if index not in self.available[slot]:
                raise InvalidCommand(f"{command.ability.name}: unit {tag} can't use it now")
            slots.append(slot)
        if len(set(slots)) != len(slots):
            raise InvalidCommand(f"{command.ability.name}: a unit is selected twice")

        target = command.target
        if spec.target == Target.NONE:
            if target is not None:
                raise InvalidCommand(f"{command.ability.name} takes no target")
            return EncodedCommand(index, tuple(sorted(slots)), TargetKind.NONE, queued=command.queued)
        if target is None:
            raise InvalidCommand(f"{command.ability.name} needs a target")
        if isinstance(target, Point2) or (isinstance(target, tuple) and len(target) == 2):
            if spec.target == Target.UNIT:
                raise InvalidCommand(f"{command.ability.name} needs a unit target, not a point")
            cell, sub = self.grid.encode(target)
            return EncodedCommand(index, tuple(sorted(slots)), TargetKind.POINT, cell=cell, sub=sub,
                                  queued=command.queued)
        token = self.token_slot.get(int(target))
        if token is None:
            raise InvalidCommand(f"{command.ability.name}: target {target} is not an entity token this step")
        return EncodedCommand(index, tuple(sorted(slots)), TargetKind.TOKEN, target_token=token,
                              queued=command.queued)

    def decode(self, encoded: EncodedCommand) -> Command:
        """The command an encoded command stands for, with points at sub-cell centres."""
        spec = ABILITIES[encoded.ability]
        if spec.ability is None:
            raise InvalidCommand("END_STEP is not a command")
        units = tuple(int(self.own_tags[s]) for s in encoded.units)
        target: int | Point2 | None = None
        if encoded.target_kind == TargetKind.TOKEN:
            target = int(self.token_tags[encoded.target_token])
        elif encoded.target_kind == TargetKind.POINT:
            target = self.grid.decode(encoded.cell, encoded.sub)
        return Command(spec.ability, units, target, encoded.queued)


def available_indices(abilities: Iterable[AbilityId | int], index_map: Mapping[int, int]) -> frozenset[int]:
    """ABILITIES indices of a unit's available abilities (game ids, specific or generic)."""
    result = set()
    for ability in abilities:
        index = index_map.get(int(ability.value if isinstance(ability, AbilityId) else ability))
        if index is not None:
            result.add(index)
    return frozenset(result)


# ---------------------------------------------------------------------------
# Recording layout of a step's commands
# ---------------------------------------------------------------------------

def pack_commands(commands: list[EncodedCommand], n_own: int) -> dict[str, np.ndarray]:
    """A step's commands as fixed-size arrays, padded with END_STEP."""
    if len(commands) > MAX_COMMANDS:
        raise ValueError(f"{len(commands)} commands; at most {MAX_COMMANDS} per step")
    k = MAX_COMMANDS
    out = {
        "ability": np.zeros(k, dtype=np.int16),
        "units": np.zeros((k, n_own), dtype=bool),
        "target_kind": np.zeros(k, dtype=np.int8),
        "target_token": np.full(k, -1, dtype=np.int16),
        "cell": np.full(k, -1, dtype=np.int16),
        "sub": np.full(k, -1, dtype=np.int8),
        "queued": np.zeros(k, dtype=bool),
    }
    for i, c in enumerate(commands):
        out["ability"][i] = c.ability
        out["units"][i, list(c.units)] = True
        out["target_kind"][i] = int(c.target_kind)
        out["target_token"][i] = c.target_token
        out["cell"][i] = c.cell
        out["sub"][i] = c.sub
        out["queued"][i] = c.queued
    return out


def unpack_commands(arrays: Mapping[str, np.ndarray]) -> list[EncodedCommand]:
    """The inverse of pack_commands for one step."""
    commands = []
    for i in range(len(arrays["ability"])):
        ability = int(arrays["ability"][i])
        if ability == END_STEP:
            break
        commands.append(EncodedCommand(
            ability=ability,
            units=tuple(int(s) for s in np.flatnonzero(arrays["units"][i])),
            target_kind=TargetKind(int(arrays["target_kind"][i])),
            target_token=int(arrays["target_token"][i]),
            cell=int(arrays["cell"][i]),
            sub=int(arrays["sub"][i]),
            queued=bool(arrays["queued"][i]),
        ))
    return commands
