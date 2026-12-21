"""A small example teacher: it shows the API and tests the recorder; it isn't meant to win.

It drones to 16 per hatchery, keeps supply ahead, builds a pool, makes a queen per
hatchery that injects, makes zerglings, and attack-moves them at the enemy start once
it has 16.
"""

from __future__ import annotations

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId

from hannibal.actions import Command
from hannibal.teachers.base import Teacher

DRONES_PER_HATCHERY = 16
ATTACK_AT_LINGS = 16


class ExampleTeacher(Teacher):
    name = "example"

    def decide(self) -> list[Command]:
        commands: list[Command] = []
        larva = list(self.larva)

        # Supply: an overlord when 3 or less is left and none is on the way.
        if self.supply_left <= 3 and self.supply_cap < 200 and not self.already_pending(UnitTypeId.OVERLORD):
            able = self.able(AbilityId.LARVATRAIN_OVERLORD, larva)
            if able:
                commands.append(Command(AbilityId.LARVATRAIN_OVERLORD, units=(able[0],)))
                larva = [l for l in larva if l.tag != able[0]]

        # Idle drones go back to mining.
        idle = [d.tag for d in self.workers.idle if d.tag in self.tokens]
        if idle and self.mineral_field and self.townhalls:
            patch = self.mineral_field.closest_to(self.townhalls.first)
            commands.append(Command(AbilityId.HARVEST_GATHER, units=tuple(idle), target=patch.tag))

        pool = self.structures(UnitTypeId.SPAWNINGPOOL)
        drones = self.units(UnitTypeId.DRONE).amount + self.already_pending(UnitTypeId.DRONE)

        # Pool at 13 drones, a few tiles from the main hatchery toward the map centre.
        if not pool and drones >= 13 and self.townhalls:
            builder = self.workers.closest_to(self.townhalls.first)
            if self.can(AbilityId.ZERGBUILD_SPAWNINGPOOL, builder):
                spot = self.townhalls.first.position.towards(self.game_info.map_center, 7)
                commands.append(Command(AbilityId.ZERGBUILD_SPAWNINGPOOL, units=(builder.tag,), target=spot))

        # Drones up to 16 a hatchery; after the pool is done, zerglings take the rest.
        want = DRONES_PER_HATCHERY * max(self.townhalls.amount, 1) - drones
        if want > 0:
            able = self.able(AbilityId.LARVATRAIN_DRONE, larva)[: int(min(want, self.minerals // 50))]
            if able:
                commands.append(Command(AbilityId.LARVATRAIN_DRONE, units=tuple(able)))
        elif pool.ready:
            able = self.able(AbilityId.LARVATRAIN_ZERGLING, larva)[: int(self.minerals // 50)]
            if able:
                commands.append(Command(AbilityId.LARVATRAIN_ZERGLING, units=tuple(able)))

        # A queen per hatchery, and injects.
        if pool.ready:
            queens = self.units(UnitTypeId.QUEEN)
            if queens.amount + self.already_pending(UnitTypeId.QUEEN) < self.townhalls.amount:
                hatch = [h.tag for h in self.townhalls.idle if self.can(AbilityId.TRAINQUEEN_QUEEN, h)]
                if hatch:
                    commands.append(Command(AbilityId.TRAINQUEEN_QUEEN, units=(hatch[0],)))
            for queen in queens:
                if self.can(AbilityId.EFFECT_INJECTLARVA, queen) and self.townhalls:
                    hatch = self.townhalls.closest_to(queen)
                    commands.append(Command(AbilityId.EFFECT_INJECTLARVA, units=(queen.tag,), target=hatch.tag))
                    break

        # Attack with every zergling once there are enough.
        lings = self.units(UnitTypeId.ZERGLING)
        if lings.amount >= ATTACK_AT_LINGS:
            ready = self.able(AbilityId.ATTACK, lings.idle)
            if ready:
                target = self.enemy_start_locations[0]
                commands.append(Command(AbilityId.ATTACK, units=tuple(ready), target=target))

        return commands
