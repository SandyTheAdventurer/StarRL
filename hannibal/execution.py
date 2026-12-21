"""Carrying out arch5 commands (hannibal/actions.py) in the game.

execute() turns one checked Command into python-sc2 unit commands. Points are rounded
to their sub-cell centre, so a teacher's point lands where the policy's would. A
token given to a point ability means that unit's exact position. Buildings are the one
scripted assist: their point is kept if the building fits there, else snapped to the
nearest valid spot (extractors to a free geyser, hatcheries to an expansion).
"""

from __future__ import annotations

import math

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.unit_command import UnitCommand

from hannibal.actions import ABILITIES, ABILITY_INDEX, Command, MapGrid, Target

SNAP_DISTANCE = 8          # tiles a building may move to find a valid spot
EXPANSION_SNAP = 8.0       # a hatchery within this many tiles of an expansion goes on it
TUMOR_SNAP = 4             # tiles a creep tumor may move to find creep


async def execute(bot, grid: MapGrid, command: Command) -> bool:
    """Issue a command that StepContext.encode accepted. Returns False when nothing was
    issued: every unit is gone, the target is gone, or no spot fits the building."""
    spec = ABILITIES[ABILITY_INDEX[command.ability]]
    units = [u for u in (bot.all_own_units.find_by_tag(t) for t in command.units) if u is not None]
    if not units:
        return False

    target: Point2 | Unit | None = None
    if command.target is not None:
        if isinstance(command.target, (Point2, tuple)):
            target = grid.round(command.target)
        else:
            unit = bot.all_units.find_by_tag(int(command.target))
            if unit is None:
                return False
            target = unit.position if spec.target == Target.POINT else unit

    if spec.kind == "build":
        target = await _place(bot, spec.builds, command.ability, target)
        if target is None:
            return False

    for unit in units:
        bot.actions.append(UnitCommand(command.ability, unit, target=target, queue=command.queued))
        bot.unit_tags_received_action.add(unit.tag)
    return True


async def _place(bot, building: UnitTypeId | None, ability: AbilityId, target) -> Point2 | Unit | None:
    """Where a build actually goes."""
    if building == UnitTypeId.EXTRACTOR:
        return _free_geyser(bot, target)
    if not isinstance(target, Point2):
        return None
    if building == UnitTypeId.HATCHERY:
        spot = _expansion_near(bot, target)
        if spot is not None and await bot.can_place_single(AbilityId.ZERGBUILD_HATCHERY, spot):
            return spot
    if building == UnitTypeId.CREEPTUMOR:
        return await bot.find_placement(
            AbilityId.ZERGBUILD_CREEPTUMOR, near=target, max_distance=TUMOR_SNAP,
            random_alternative=False, placement_step=1,
        )
    assert building is not None
    near = _footprint_aligned(bot, building, target)
    return await bot.find_placement(
        building, near=near, max_distance=SNAP_DISTANCE, random_alternative=False, placement_step=1,
    )


def _footprint_aligned(bot, building: UnitTypeId, point: Point2) -> Point2:
    """Buildings of odd size (3x3, 5x5) sit on half-tile centres, even ones on whole tiles."""
    radius = bot.game_data.units[building.value].footprint_radius or 1.0
    odd = round(radius * 2) % 2 == 1

    def align(v: float) -> float:
        return math.floor(v) + 0.5 if odd else float(round(v))

    return Point2((align(point.x), align(point.y)))


def _expansion_near(bot, point: Point2) -> Point2 | None:
    locations = bot.expansion_locations_list
    if not locations:
        return None
    nearest = min(locations, key=lambda p: p.distance_to_point2(point))
    return nearest if nearest.distance_to_point2(point) <= EXPANSION_SNAP else None


def _free_geyser(bot, target) -> Unit | None:
    """The targeted geyser if no extractor stands on it, else the nearest free one."""
    taken = [g.position for g in bot.gas_buildings] + [g.position for g in bot.enemy_structures.filter(
        lambda s: s.type_id in {UnitTypeId.EXTRACTOR, UnitTypeId.EXTRACTORRICH, UnitTypeId.REFINERY,
                                UnitTypeId.REFINERYRICH, UnitTypeId.ASSIMILATOR, UnitTypeId.ASSIMILATORRICH})]
    free = bot.vespene_geyser.filter(lambda g: all(g.position.distance_to_point2(p) > 1.0 for p in taken))
    if not free:
        return None
    if isinstance(target, Unit) and target in free:
        return target
    anchor = target.position if isinstance(target, Unit) else target
    if anchor is None:
        return None
    nearest = free.closest_to(anchor)
    return nearest if nearest.distance_to(anchor) <= SNAP_DISTANCE else None
