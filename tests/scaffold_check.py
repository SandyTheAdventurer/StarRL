"""Plays one short game against the built-in AI, tries every Scaffold action, and checks
the observation and the reward on the live game. Exits with 1 if any check fails.

test_scaffold.py runs it in its own process. To run it by hand, from the repo root:
    PYTHONPATH=. python3 tests/scaffold_check.py
"""

import math
import sys

import numpy as np
from sc2 import maps
from sc2.data import Difficulty, Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.main import run_game
from sc2.player import Bot, Computer

from hannibal.scaffold import ACTION_IDS, ENTITY_BUDGETS, N_UNIT_TYPES, Scaffold

# Iterations at which the observation and the reward are checked on the live game.
OBSERVATION_CHECKS = (0, 100, 300)


# The units of architecture 3: (action, unit it makes). Each gets its own check step.
NEW_UNIT_ACTIONS = (
    ("train_mutalisk", UnitTypeId.MUTALISK),
    ("train_corruptor", UnitTypeId.CORRUPTOR),
    ("train_hydralisk", UnitTypeId.HYDRALISK),
    ("train_ultralisk", UnitTypeId.ULTRALISK),
    ("train_infestor", UnitTypeId.INFESTOR),
    ("train_swarm_host", UnitTypeId.SWARMHOSTMP),
    ("train_viper", UnitTypeId.VIPER),
    ("train_brood_lord", UnitTypeId.BROODLORD),
    ("train_ravager", UnitTypeId.RAVAGER),
)
SPELLS = {
    AbilityId.EFFECT_CORROSIVEBILE, AbilityId.FUNGALGROWTH_FUNGALGROWTH,
    AbilityId.EFFECT_SPAWNLOCUSTS, AbilityId.PARASITICBOMB_PARASITICBOMB,
    AbilityId.BLINDINGCLOUD_BLINDINGCLOUD,
}
# Spells are checked soon after the spawn, before the enemy clump spreads out.
SPAWN_AT, ENERGY_AT, SPELLS_AT, UNITS_FROM = 10, 12, 14, 30   # iterations
ENERGY = 1   # debug_set_unit_value: 1 energy, 2 life, 3 shields


class TestAllActionsBot(Scaffold):
    def __init__(self):
        super().__init__()
        self._action_results = {}
        self._results_ready = False
        self._observation_errors = []
        self._observations_checked = 0
        self.spells_cast: set[AbilityId] = set()
        self.unit_results: dict[str, str] = {}   # action -> "ok" or what went wrong

    async def on_step(self, iteration: int):
        if iteration in OBSERVATION_CHECKS:
            self._check_observation(iteration)

        await self._check_new_units(iteration)

        if iteration == 0:
            self._action_results = {}
            for action_idx in range(self.total_actions):
                try:
                    success = await self._execute_action(action_idx)
                    self._action_results[action_idx] = ("ok", success)
                except Exception as e:
                    self._action_results[action_idx] = ("error", str(e))

            self._results_ready = True
            failed = [(idx, msg) for idx, (status, msg) in self._action_results.items() if status == "error"]
            print(f"\n=== Iteration {iteration}: tested {self.total_actions} actions ===")
            if failed:
                print(f"FAILED: {failed}")
                sys.exit(1)
            else:
                print("All actions OK")

    async def _check_new_units(self, iteration: int):
        """Every unit action of architecture 3 and every spell, with debug commands that
        hand over the tech, the casters and an enemy clump to cast on."""
        client = self.client
        start = self.start_location
        front = start.towards(self.game_info.map_center, 12)
        enemy = front.towards(self.game_info.map_center, 2)
        if iteration == SPAWN_AT:
            # One building on each of the nearest expansions, where even a Hive fits. Beside
            # the main, the Hive and the cavern had no room at one of the map's two starts.
            spots = sorted((p for p in self.expansion_locations_list if p.distance_to(start) > 5), key=start.distance_to)
            print(f"start {start}")
            await client.debug_all_resources()
            await client.debug_fast_build()
            await client.debug_god()   # the casters must live until they cast
            await client.debug_create_unit([
                *[[building, 1, spot, 1] for building, spot in zip(
                    (UnitTypeId.SPIRE, UnitTypeId.GREATERSPIRE, UnitTypeId.HYDRALISKDEN, UnitTypeId.ULTRALISKCAVERN,
                     UnitTypeId.INFESTATIONPIT, UnitTypeId.ROACHWARREN, UnitTypeId.HIVE), spots)],
                [UnitTypeId.OVERLORD, 15, start, 1],
                [UnitTypeId.ROACH, 2, start, 1],
                [UnitTypeId.CORRUPTOR, 2, start, 1],
                [UnitTypeId.RAVAGER, 2, front, 1],
                [UnitTypeId.INFESTOR, 2, front, 1],
                [UnitTypeId.SWARMHOSTMP, 1, front, 1],
                [UnitTypeId.VIPER, 2, front, 1],
                [UnitTypeId.MARINE, 8, enemy, 2],
                [UnitTypeId.VIKINGFIGHTER, 4, front, 2],
            ])
        elif iteration == ENERGY_AT:
            casters = self.units.of_type({UnitTypeId.INFESTOR, UnitTypeId.VIPER})
            await client.debug_set_unit_value(casters, ENERGY, 200)
        elif iteration == SPELLS_AT:
            before = len(self.actions)
            casts = await self.cast_spells()
            self.spells_cast = {action.ability for action in self.actions[before:]}
            print(f"cast_spells: {casts} casts, {sorted(a.name for a in self.spells_cast)}")
            for viper in self.units(UnitTypeId.VIPER):
                near = self.enemy_units.closer_than(11, viper)
                print(f"  viper energy {viper.energy:.0f}, enemies within 11: "
                      f"{near.flying.amount} air, {near.not_flying.amount} ground")
        elif iteration >= UNITS_FROM and (iteration - UNITS_FROM) % 4 == 0:
            index = (iteration - UNITS_FROM) // 4
            if index < len(NEW_UNIT_ACTIONS):
                name, unit = NEW_UNIT_ACTIONS[index]
                action = ACTION_IDS[name]
                legal = bool((await self.get_action_mask())[action])
                done = await self._execute_action(action)
                self.unit_results[name] = "ok" if legal and done else (
                    f"legal={legal}, executed={done}, larva={self.larva.amount}, "
                    f"supply_left={self.supply_left}, hive={self.structures(UnitTypeId.HIVE).ready.amount}"
                )
                print(f"{name} ({unit.name}): {self.unit_results[name]}")

    def _check_observation(self, iteration: int):
        """Observation shapes, ranges and token counts, plus a reward step, on real game state."""
        try:
            spatial, resources, entities = self.get_observation()
            spatial_shape, n_resources, entity_shape = self.observation_space
            assert spatial.shape == spatial_shape, spatial.shape
            assert resources.shape == (n_resources,), resources.shape
            assert entities.shape == entity_shape, entities.shape
            for name, array in (("spatial", spatial), ("resources", resources), ("entities", entities)):
                assert np.isfinite(array).all(), f"{name} has non-finite values"
            assert spatial.min() >= 0 and spatial.max() <= 1, (spatial.min(), spatial.max())
            assert entities[:, 0].max() < N_UNIT_TYPES
            own_units = entities[:ENTITY_BUDGETS[0]]
            assert int((own_units[:, 0] > 0).sum()) == min(len(self.units), ENTITY_BUDGETS[0])

            metrics = self._collect_metrics()
            if iteration == 0:
                # A game starts with 12 drones, a hatchery and nothing else.
                assert metrics["worker_supply"] == 12 and metrics["army_value"] == 0, metrics
                assert metrics["hatcheries"] == 1 and metrics["tech_level"] == 0, metrics
                assert metrics["value_killed"] == 0 and metrics["value_lost"] == 0, metrics
            terms = self._potential_terms(metrics)
            assert all(0.0 <= term <= 1.0 for term in terms.values()), terms
            # The reward of the steps since the last check (0 at the first one, which ends none).
            reward = self._compute_step_reward()
            assert math.isfinite(reward) and -3.0 <= reward <= 3.0, reward
            assert math.isfinite(self.final_potential()), self.final_potential()
            self._observations_checked += 1
        except Exception as e:
            self._observation_errors.append((iteration, repr(e)))


def main():
    bot = TestAllActionsBot()

    result = run_game(
        maps.get("CeruleanFallLE"),
        [Bot(race=Race.Zerg, ai=bot), Computer(Race.Random, Difficulty.Easy)],
        realtime=False,
        game_time_limit=5 * 60,
    )

    print(f"\nGame result: {result}")
    failed = [(idx, msg) for idx, (status, msg) in bot._action_results.items() if status == "error"]
    if failed:
        print(f"Failed actions: {failed}")
        for idx, msg in failed:
            print(f"  Action {idx}: {msg}")
        sys.exit(1)
    if bot._observation_errors:
        print(f"Observation checks failed: {bot._observation_errors}")
        sys.exit(1)
    missing_spells = SPELLS - bot.spells_cast
    if missing_spells:
        print(f"Spells not cast: {sorted(a.name for a in missing_spells)}")
        sys.exit(1)
    failed_units = {name: why for name, why in bot.unit_results.items() if why != "ok"}
    if failed_units or len(bot.unit_results) != len(NEW_UNIT_ACTIONS):
        print(f"Unit actions failed: {failed_units}; checked {sorted(bot.unit_results)}")
        sys.exit(1)
    print(f"New unit actions OK ({len(bot.unit_results)}), spells OK ({len(bot.spells_cast)})")
    if bot._observations_checked == 0:
        print("No observation was checked")
        sys.exit(1)
    print(f"Observation checks OK ({bot._observations_checked})")


if __name__ == "__main__":
    main()
