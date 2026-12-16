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
from sc2.main import run_game
from sc2.player import Bot, Computer

from hannibal.scaffold import ENTITY_BUDGETS, N_UNIT_TYPES, Scaffold

# Iterations at which the observation and the reward are checked on the live game.
OBSERVATION_CHECKS = (0, 100, 300)


class TestAllActionsBot(Scaffold):
    def __init__(self):
        super().__init__()
        self._action_results = {}
        self._results_ready = False
        self._observation_errors = []
        self._observations_checked = 0

    async def on_step(self, iteration: int):
        if iteration in OBSERVATION_CHECKS:
            self._check_observation(iteration)

        if iteration > 0 and self._results_ready:
            return

        if iteration % 5 != 0:
            return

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
                assert metrics["worker_supply"] == 12 and metrics["army_supply"] == 0, metrics
                assert metrics["hatcheries"] == 1 and metrics["tech_buildings"] == 0, metrics
                assert metrics["value_killed"] == 0 and metrics["value_lost"] == 0, metrics
            terms = self._potential_terms(metrics)
            assert all(0.0 <= term <= 1.0 for term in terms.values()), terms
            # The reward of the steps since the last check (0 at the first one, which ends none).
            reward = self._compute_step_reward()
            assert math.isfinite(reward) and -3.0 <= reward <= 3.0, reward
            assert math.isfinite(self._terminal_shaping()), self._terminal_shaping()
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
    if bot._observations_checked == 0:
        print("No observation was checked")
        sys.exit(1)
    print(f"Observation checks OK ({bot._observations_checked})")


if __name__ == "__main__":
    main()
