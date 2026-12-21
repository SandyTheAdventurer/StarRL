"""Reward probe: play short games and print the shaped reward of every step, to check its
scale and sign before training on it.

Settings are in reward_probe.toml next to this file. Run from the repo root:

    python -m tools.reward_probe

The probe player is a bot file from opponents/ with Scaffold's reward attached, or an
untrained StarAgent. With offline = true it scores made-up steps with Scaffold's reward
instead of playing.
"""

from __future__ import annotations

import csv
import importlib.util
import inspect
import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from sc2 import maps
from sc2.bot_ai import BotAI
from sc2.data import Difficulty, Race
from sc2.main import run_game
from sc2.player import Bot, Computer

from hannibal.agent import LOSS_REWARD, TIE_REWARD, WIN_REWARD, StarAgent
from hannibal.scaffold import ACTION_NAMES, Scaffold

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).with_name("reward_probe.toml")


@dataclass
class RewardStats:
    values: list[float] = field(default_factory=list)

    def add(self, value: float) -> None:
        self.values.append(float(value))

    def summary(self) -> str:
        if not self.values:
            return "no rewards recorded"

        min_reward = min(self.values)
        max_reward = max(self.values)
        avg_reward = mean(self.values)
        nonzero = sum(1 for value in self.values if value != 0.0)

        return (
            f"count={len(self.values)} min={min_reward:.4f} max={max_reward:.4f} "
            f"mean={avg_reward:.4f} nonzero={nonzero}"
        )


class CSVLogger:
    def __init__(self, path: str):
        self.path = path
        self._file = None
        self._writer = None
        self._open()

    def _open(self) -> None:
        is_new = not os.path.exists(self.path) or os.path.getsize(self.path) == 0
        self._file = open(self.path, "a", newline="")
        self._writer = csv.writer(self._file)
        if is_new:
            self._writer.writerow(
                [
                    "match",
                    "iteration",
                    "reward",
                    "action",
                    "action_succeeded",
                    "agent",
                    "opponent",
                ]
            )

    def log(self, match_idx: int, iteration: int, reward: float, action: str, action_succeeded: int, agent: str, opponent: str) -> None:
        if self._writer is None:
            return
        self._writer.writerow(
            [
                match_idx,
                iteration,
                f"{reward:.6f}",
                action,
                action_succeeded,
                agent,
                opponent,
            ]
        )

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None


# One step's metrics in a one-base mid game: what Scaffold's reward reads (see
# Scaffold._collect_metrics). Each offline scenario changes some of them in one step.
BASELINE_METRICS = {
    "worker_supply": 20.0,        # drones, eggs included
    "idle_workers": 0.0,
    "hatcheries": 1.0,
    "army_value": 500.0,          # resources in army units and upgrades
    "tech_level": 0.0,            # 1 with a Lair, 2 with a Hive
    "bank": 200.0,                # unspent minerals plus gas
    "supply_blocked": 0.0,
    "enemy_near_base": 0.0,       # enemy combat units near our townhalls
    "value_killed": 0.0,          # resources of the enemy units and structures destroyed
    "value_killed_economy": 0.0,  # of which workers and townhalls
    "value_lost": 0.0,            # resources of ours lost
}

# (name, changes to BASELINE_METRICS in one step).
OFFLINE_SCENARIOS: list[tuple[str, dict[str, float]]] = [
    ("nothing changes", {}),
    ("drone ordered", {"worker_supply": 1, "bank": -50}),
    ("4 drones go idle", {"idle_workers": 4}),
    ("zergling pair ordered", {"army_value": 50, "bank": -50}),
    ("roach ordered", {"army_value": 100, "bank": -100}),
    ("1000 resources banked", {"bank": 1000}),
    ("supply blocked", {"supply_blocked": 1}),
    ("hatchery started", {"hatcheries": 1, "worker_supply": -1, "bank": -300}),
    ("lair finished", {"tech_level": 1}),
    ("10 enemy units at our base", {"enemy_near_base": 10}),
    ("4 drones lost", {"worker_supply": -4, "value_lost": 200}),
    ("4 enemy workers killed", {"value_killed": 200, "value_killed_economy": 200}),
    ("Command Center destroyed", {"value_killed": 400, "value_killed_economy": 400}),
    ("army worth 1000 lost for 2000", {"army_value": -1000, "value_lost": 1000, "value_killed": 2000}),
    ("army worth 1000 lost for 1000", {"army_value": -1000, "value_lost": 1000, "value_killed": 1000}),
    ("army worth 1000 lost for 400", {"army_value": -1000, "value_lost": 1000, "value_killed": 400}),
    ("last hatchery destroyed", {"hatcheries": -1, "value_lost": 350}),
]


def score_scenarios(scaffold: Scaffold) -> list[float]:
    """Scaffold's step reward for each of OFFLINE_SCENARIOS."""
    rewards = []
    for _name, changes in OFFLINE_SCENARIOS:
        current = dict(BASELINE_METRICS)
        for key, change in changes.items():
            current[key] += change
        rewards.append(scaffold._shaped_reward(dict(BASELINE_METRICS), current))
    return rewards


def weights_no_scenario_uses(scaffold: Scaffold) -> list[str]:
    """The reward weights no scenario's reward changes with: weights the reward ignores,
    or terms that need a scenario."""
    weights = scaffold._reward_weights
    rewards = score_scenarios(scaffold)
    unused = []
    for key in sorted(weights):
        original = weights[key]
        weights[key] = original * 2.0 if original else 1.0
        try:
            if score_scenarios(scaffold) == rewards:
                unused.append(key)
        finally:
            weights[key] = original
    return unused


def offline_reward_report(scaffold: Scaffold) -> None:
    """Print Scaffold's reward for the made-up steps of OFFLINE_SCENARIOS, the potential
    they start from, and the reward weights."""
    weights = scaffold._reward_weights
    potential = scaffold._potential(BASELINE_METRICS)
    print("[RewardProbe] offline: Scaffold's step reward for made-up steps in a one-base game")
    print("[RewardProbe] (before the stage's shaping_scale; each step is clipped to [-3, 3])")
    print(f"[RewardProbe] potential before each step: {potential:.4f}")
    for name, term in scaffold._potential_terms(BASELINE_METRICS).items():
        print(f"[RewardProbe]   {name:<12} {term:.3f} x {weights[name]:.2f} = {term * weights[name]:.4f}")
    print("[RewardProbe] step rewards")
    for (name, _changes), reward in zip(OFFLINE_SCENARIOS, score_scenarios(scaffold)):
        print(f"[RewardProbe]   {name:<32} {reward:+.4f}")
    most = sum(weights[name] for name in scaffold._potential_terms(BASELINE_METRICS))
    print(f"[RewardProbe] a game's shaping adds up to Φ(end) - Φ(start), at most {most:.2f}; "
          f"nothing is paid back at the end")
    print(f"[RewardProbe] the result, unscaled: win {WIN_REWARD:+.1f}, tie {TIE_REWARD:+.1f}, loss {LOSS_REWARD:+.1f}")

    print("[RewardProbe] reward weights")
    for key in sorted(weights):
        print(f"[RewardProbe]   {key}: {weights[key]:+.4f}")
    unused = weights_no_scenario_uses(scaffold)
    if unused:
        print(f"[RewardProbe] no scenario's reward depends on: {', '.join(unused)}")


def record_step_reward(bot, iteration: int, reward: float, action: str, succeeded: int) -> None:
    """Keep, log and print the reward of a probe player's step `iteration`."""
    bot.reward_stats.add(reward)
    if bot.csv_logger is not None:
        bot.csv_logger.log(bot.match_idx, iteration, reward, action, succeeded, bot.agent_name, bot.opponent_name)
    print(f"[RewardProbe] iter={iteration} action={action} success={succeeded} step_reward={reward:.4f}")


def report_game_end(bot, result) -> None:
    """Print how a probe player's game ended: the result, the potential its last step pays
    back, the trade balance and the step rewards."""
    last = bot._prev_metrics or {}
    print(f"[RewardProbe] game_result={result.name}")
    print(f"[RewardProbe] potential at the end: {bot.final_potential():+.4f}")
    print(f"[RewardProbe] trade balance: {last.get('value_killed', 0.0) - last.get('value_lost', 0.0):+.0f} resources")
    print(f"[RewardProbe] reward_summary: {bot.reward_stats.summary()}")


def discover_bots() -> list[str]:
    """The bot files in opponents/, as paths from the repo root."""
    return sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "opponents").glob("*/*.py")
        if path.name != "__init__.py"
    )


def resolve_bot_path(setting: str) -> str | None:
    """A bot file from reward_probe.toml as an absolute path; None for "" (no bot file)."""
    if not setting:
        return None
    path = ROOT / setting
    if not path.is_file():
        available = "\n".join(f"  {bot}" for bot in discover_bots())
        raise SystemExit(f"{CONFIG_PATH.name}: there is no bot file {setting}. Bot files:\n{available}")
    return str(path)


def load_bot_class_from_path(path: str) -> type | None:
    path = os.path.abspath(path)
    if not os.path.exists(path):
        return None
    name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)  # type: ignore[arg-type]
    except Exception:
        return None
    for _, obj in inspect.getmembers(mod, inspect.isclass):
        try:
            if issubclass(obj, BotAI) and obj is not BotAI:
                return obj
        except Exception:
            continue
    return None


def infer_race_from_path(path: str) -> Race:
    norm = path.replace("\\", "/")
    if "/zerg/" in norm:
        return Race.Zerg
    if "/protoss/" in norm:
        return Race.Protoss
    if "/terran/" in norm:
        return Race.Terran
    return Race.Random


def build_scripted_probe_class(bot_class: type) -> type:
    class ScriptedRewardProbe(bot_class, Scaffold):
        def __init__(self, csv_logger: CSVLogger | None = None, agent_name: str = "scripted", opponent_name: str = "opponent", match_idx: int = 1):
            Scaffold.__init__(self, log_level=0)
            try:
                bot_class.__init__(self)
            except Exception:
                pass
            self.reward_stats = RewardStats()
            self.csv_logger = csv_logger
            self.agent_name = agent_name
            self.opponent_name = opponent_name
            self.match_idx = match_idx

        async def on_start(self):
            if hasattr(bot_class, "on_start"):
                await bot_class.on_start(self)
            self.reset_cumulative_stats()

        async def on_step(self, iteration: int):
            if hasattr(bot_class, "on_step"):
                await bot_class.on_step(self, iteration)
            # The reward of the step this observation ends; the first observation ends none.
            reward = self._compute_step_reward()
            if iteration > 0:
                record_step_reward(self, iteration - 1, reward, "scripted", 0)

        async def on_end(self, result):
            if hasattr(bot_class, "on_end"):
                await bot_class.on_end(self, result)
            report_game_end(self, result)

    ScriptedRewardProbe.__name__ = f"ScriptedRewardProbe_{bot_class.__name__}"
    return ScriptedRewardProbe


class RewardProbeBot(StarAgent):
    def __init__(self, csv_logger: CSVLogger | None = None, agent_name: str = "staragent", opponent_name: str = "opponent", match_idx: int = 1):
        super().__init__(train_mode=False)
        self.reward_stats = RewardStats()
        self.csv_logger = csv_logger
        self.agent_name = agent_name
        self.opponent_name = opponent_name
        self.match_idx = match_idx

    def _compute_step_reward(self) -> float:
        reward = super()._compute_step_reward()
        # The reward is the last step's; there is none at the first observation.
        if self._last_action is not None:
            action_idx, succeeded = self._last_action
            record_step_reward(self, self.step, reward, ACTION_NAMES[action_idx], int(succeeded))
        return reward

    async def on_end(self, result):
        await super().on_end(result)
        report_game_end(self, result)


def main() -> None:
    with CONFIG_PATH.open("rb") as f:
        config = tomllib.load(f)

    if config.get("offline", False):
        offline_reward_report(Scaffold())
        return

    difficulty = Difficulty[config.get("difficulty", "Easy")]
    map_name = config.get("map", "CeruleanFallLE")
    time_limit = config.get("time_limit_seconds", 5 * 60)
    matches = config.get("matches", 1)
    agent_path = resolve_bot_path(config.get("agent", "opponents/zerg/zerg_rush.py"))
    opponent_path = resolve_bot_path(config.get("opponent", "opponents/terran/cyclone_push.py"))

    probe_class = None
    if agent_path is not None:
        agent_class = load_bot_class_from_path(agent_path)
        if agent_class is None:
            print(f"[RewardProbe] failed to load agent bot from {agent_path}; using StarAgent instead")
        else:
            probe_class = build_scripted_probe_class(agent_class)
    if probe_class is not None and agent_path is not None:
        agent_race = infer_race_from_path(agent_path)
        agent_name = os.path.basename(agent_path)
    else:
        agent_race = Race.Zerg
        agent_name = "staragent"

    opponent_class = None
    opponent_race = Race.Random
    if opponent_path is not None:
        opponent_race = infer_race_from_path(opponent_path)
        opponent_class = load_bot_class_from_path(opponent_path)
        if opponent_class is None:
            print(f"[RewardProbe] failed to load opponent bot from {opponent_path}; falling back to Computer")
    if opponent_class is not None and opponent_path is not None:
        opponent_name = os.path.basename(opponent_path)
    else:
        opponent_name = f"Computer_{difficulty.name}"

    csv_setting = config.get("csv", "reward_probe.csv")
    csv_logger = CSVLogger(str(ROOT / csv_setting)) if csv_setting else None

    print(
        f"[RewardProbe] running map={map_name} difficulty={difficulty.name} "
        f"time_limit={time_limit}s agent={agent_name} opponent={opponent_name}"
    )
    for match_i in range(matches):
        # A new probe bot each match, so nothing carries over between games.
        agent_bot = None
        try:
            if probe_class is not None:
                agent_bot = probe_class(
                    csv_logger=csv_logger,
                    agent_name=agent_name,
                    opponent_name=opponent_name,
                    match_idx=match_i + 1,
                )
            else:
                agent_bot = RewardProbeBot(
                    csv_logger=csv_logger,
                    agent_name=agent_name,
                    opponent_name=opponent_name,
                    match_idx=match_i + 1,
                )
            if opponent_class is None:
                opponent_player = Computer(Race.Random, difficulty)
            else:
                opponent_player = Bot(race=opponent_race, ai=opponent_class())

            result = run_game(
                maps.get(map_name),
                [Bot(agent_race, agent_bot), opponent_player],
                realtime=False,
                game_time_limit=time_limit,
            )
            print(f"[RewardProbe] match={match_i+1}/{matches} result={result}")
            print(f"[RewardProbe] final_summary: {agent_bot.reward_stats.summary()}")
        except Exception as exc:
            print(f"[RewardProbe] live SC2 match failed: {exc}")
            offline_reward_report(agent_bot if agent_bot is not None else Scaffold())

    if csv_logger is not None:
        csv_logger.close()

if __name__ == "__main__":
    main()