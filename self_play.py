"""Train Hannibal from scratch, following the curriculum in train.toml.

Each round plays one game against an opponent the current curriculum stage picks (see
curriculum.py); StarAgent trains with PPO during and after the game. Results feed the
Elo ratings, the stage's promotion check and prioritized self-play. Each round's
metrics, snapshots and promotions are logged to an alag run (see [logging] in
train.toml; run `alag` to open the viewer). Press Ctrl+C to stop: the game in progress
finishes, a checkpoint and the training state are saved, and the next run resumes
from them, logging to the same alag run.
"""

import base64
import json
import logging
import pickle
import random
import signal
import tomllib
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
from alag import ALAG
from utils import update_elo, evaluate_agent, plot_radar_chart
from sc2 import maps as sc2_maps
from sc2.data import AIBuild, Difficulty, Race, Result
from sc2.main import run_game
from sc2.player import Bot, Computer

from bots.protoss.cannon_rush import CannonRushBot
from bots.protoss.threebase_voidray import ThreebaseVoidrayBot
from bots.protoss.warpgate_push import WarpGateBot
from bots.terran.cyclone_push import CyclonePush
from bots.terran.mass_reaper import MassReaperBot
from bots.terran.noop_bot import NoopBot
from bots.terran.onebase_battlecruiser import BCRushBot
from bots.terran.proxy_rax import ProxyRaxBot
from bots.zerg.hydralisk_push import Hydralisk
from bots.zerg.onebase_broodlord import BroodlordBot
from bots.zerg.zerg_rush import ZergRushBot
from curriculum import LADDER_MAPS, Curriculum, Matchup
from scaffold import ACTION_IDS
from staragent import ARCH_VERSION, StarAgent


class PortpickerFilter(logging.Filter):
    def filter(self, record):
        return (
            "Returning a port that wasn't given by portpicker"
            not in record.getMessage()
        )


logging.getLogger().addFilter(PortpickerFilter())


class ColoredFormatter(logging.Formatter):
    COLORS = {
        "DEBUG": "\033[36m",
        "INFO": "\033[35m",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[35m",
    }
    RESET = "\033[0m"

    def format(self, record):
        original_levelname = record.levelname
        color = self.COLORS.get(original_levelname, self.RESET)
        record.levelname = f"{color}{original_levelname}{self.RESET}"
        try:
            return super().format(record)
        finally:
            record.levelname = original_levelname


logger = logging.getLogger("self_play")
logger.setLevel(logging.INFO)
logger.handlers.clear()
handler = logging.StreamHandler()
formatter = ColoredFormatter(
    fmt="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
handler.setFormatter(formatter)
logger.addHandler(handler)


TRAIN_CONFIG_PATH = Path(__file__).with_name("train.toml")
# Each model architecture trains its own line: old checkpoints can't be loaded into a
# new architecture, and Elo/round history from one line doesn't carry to the next.
CHKPT_DIR = Path("checkpoints") / f"arch{ARCH_VERSION}"
MAPS_DIR = Path("StarCraftII/maps")
ELO_RATINGS_PATH = Path(f"elo_ratings_arch{ARCH_VERSION}.json")
TRAINING_STATE_PATH = Path(f"training_state_arch{ARCH_VERSION}.json")
# train.toml's [logging] settings, with their defaults.
LOGGING_DEFAULTS = {
    "group": "hannibal",
    "experiment": f"arch{ARCH_VERSION}",
    "root": "logs",
    "system_metrics": True,
    "stall_after_minutes": 45,
}
RECENT_WINRATE_WINDOWS = [10, 20]
RECENT_SELFPLAY_WINDOWS = [5, 10]
SELFPLAY_SAVE_WINDOW = 5
ELO_INITIAL = 1200

# Scripted opponents by class name, as train.toml names them.
SCRIPTED_BOTS = {
    bot_class.__name__: (race, bot_class)
    for race, bot_class in (
        (Race.Zerg, Hydralisk),
        (Race.Zerg, BroodlordBot),
        (Race.Zerg, ZergRushBot),
        (Race.Protoss, CannonRushBot),
        (Race.Protoss, ThreebaseVoidrayBot),
        (Race.Protoss, WarpGateBot),
        (Race.Terran, CyclonePush),
        (Race.Terran, MassReaperBot),
        (Race.Terran, BCRushBot),
        (Race.Terran, ProxyRaxBot),
    )
}

RACES = {"random": Race.Random, "terran": Race.Terran, "zerg": Race.Zerg, "protoss": Race.Protoss}
AI_BUILDS = {
    "random": AIBuild.RandomBuild,
    "rush": AIBuild.Rush,
    "timing": AIBuild.Timing,
    "power": AIBuild.Power,
    "macro": AIBuild.Macro,
    "air": AIBuild.Air,
}

should_stop = False

def signal_handler(signum, frame):
    del signum, frame
    global should_stop
    logger.warning("Received Ctrl+C, finishing current round then stopping...")
    should_stop = True

def _save_elo_ratings(elo_ratings):
    with ELO_RATINGS_PATH.open("w") as f:
        json.dump(elo_ratings, f, indent=2, sort_keys=True)


def _init_recent_windows(windows):
    return {int(window): deque(maxlen=int(window)) for window in windows}


def _update_recent_windows(recent_map, result):
    for window in recent_map.values():
        window.append(result)


def _win_rate_from_results(results):
    if not results:
        return 0.0
    wins = sum(1 for r in results if r == 1)
    return wins / len(results)


def _recent_winrate_metrics(prefix, recent_map, label=None):
    metrics = {}
    for window in sorted(recent_map):
        rate = _win_rate_from_results(recent_map[window])
        if label is None:
            metrics[f"{prefix}/win_rate_last_{window}"] = rate
        else:
            metrics[f"{prefix}/{label}_win_rate_last_{window}"] = rate
    return metrics


def _checkpoint_version(path: Path):
    stem = path.stem
    if "_v" not in stem:
        return None
    version_str = stem.split("_v", 1)[1]
    if not version_str.isdigit():
        return None
    return int(version_str)


def _find_checkpoints():
    """Snapshots in CHKPT_DIR, oldest first."""
    checkpoints = []
    for path in CHKPT_DIR.glob("hannibal_v*.pt"):
        version = _checkpoint_version(path)
        if version is not None:
            checkpoints.append((version, path))
    return [path for _, path in sorted(checkpoints, key=lambda item: item[0])]


def _load_elo_ratings():
    if not ELO_RATINGS_PATH.exists():
        return {}
    with ELO_RATINGS_PATH.open("r") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return {}
    return data


def _serialize_rng_state(rng):
    raw = pickle.dumps(rng.getstate(), protocol=pickle.HIGHEST_PROTOCOL)
    return base64.b64encode(raw).decode("ascii")


def _deserialize_rng_state(state_text):
    raw = base64.b64decode(state_text.encode("ascii"))
    return pickle.loads(raw)


def _dump_recent_windows(recent_map):
    return {str(window): list(values) for window, values in recent_map.items()}


def _load_recent_windows(raw_map, windows):
    recent = _init_recent_windows(windows)
    if not raw_map:
        return recent
    for window in recent:
        values = raw_map.get(str(window), [])
        recent[window].extend(values)
    return recent


def _save_training_state(
    *,
    round_num,
    v,
    stats,
    elo_ratings,
    recent_results,
    recent_selfplay_results,
    rng,
    checkpoint_path,
    curriculum,
    alag_experiment,
):
    state = {
        "round_num": round_num,
        "version": v,
        "stats": dict(stats),
        "elo_ratings": dict(elo_ratings),
        "recent_results": _dump_recent_windows(recent_results),
        "recent_selfplay_results": _dump_recent_windows(recent_selfplay_results),
        "rng_state": _serialize_rng_state(rng),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "curriculum": curriculum.state_dict(),
        "alag_experiment": alag_experiment,
    }
    with TRAINING_STATE_PATH.open("w") as f:
        json.dump(state, f, indent=2, sort_keys=True)


def _load_training_state():
    if not TRAINING_STATE_PATH.exists():
        return None
    with TRAINING_STATE_PATH.open("r") as f:
        return json.load(f)


def _load_config():
    with TRAIN_CONFIG_PATH.open("rb") as f:
        return tomllib.load(f)


def _stage_maps(curriculum):
    """Stage name -> installed map names. Fails at startup on a map that isn't installed."""
    installed = {}
    for path in sorted(MAPS_DIR.rglob("*.SC2Map")):
        if "mini_games" not in path.parts:
            installed[path.stem] = path
    ladder = sorted(name for name, path in installed.items() if path.parent.name.startswith("Ladder"))
    result = {}
    for stage in curriculum.stages:
        names = set()
        for name in stage.maps:
            if name == LADDER_MAPS:
                if not ladder:
                    raise ValueError(f"No ladder maps found in {MAPS_DIR}")
                names.update(ladder)
            elif name in installed:
                names.add(name)
            else:
                raise ValueError(
                    f"{TRAIN_CONFIG_PATH.name}, stage {stage.name!r}: map {name!r} is not in {MAPS_DIR}"
                )
        result[stage.name] = sorted(names)
    return result


def _make_opponent(matchup: Matchup, scipio_agent: StarAgent, scipio: Bot):
    spec = matchup.spec
    if spec.kind == "passive":
        return Bot(RACES[matchup.race], NoopBot(), name="Passive")
    if spec.kind == "builtin":
        assert spec.difficulty is not None
        return Computer(RACES[spec.race], Difficulty[spec.difficulty], AI_BUILDS[spec.build])
    if spec.kind == "scripted":
        assert matchup.bot is not None
        race, bot_class = SCRIPTED_BOTS[matchup.bot]
        return Bot(race, bot_class(), name=matchup.bot)
    assert matchup.checkpoint is not None
    scipio_agent.load_checkpoint(CHKPT_DIR / matchup.checkpoint, load_optimizer=False, load_scheduler=False)
    return scipio


def _play_game(map_name, players, time_limit_seconds):
    """Hannibal's score: 1 win, 0.5 tie or timeout, 0 loss; None if the game crashed."""
    try:
        results = run_game(
            sc2_maps.get(map_name), players, realtime=False, game_time_limit=time_limit_seconds
        )
    except Exception:
        logger.exception("run_game failed; this game is not counted")
        return None
    result = results[0] if isinstance(results, list) else results
    if result == Result.Victory:
        return 1.0
    if result == Result.Defeat:
        return 0.0
    return 0.5


def _round_metrics(round_num, metrics, scores, agent_stats, stats, hannibal_elo, recent_results,
                   recent_selfplay_results, curriculum, stage_index):
    """One round's values to log: results, curriculum progress, the game's performance
    metrics and scores, and the agent's env/* and ppo/* stats."""
    total = stats["wins"] + stats["losses"] + stats["ties"]
    stage = curriculum.stages[stage_index]
    values = {
        "game/win_rate": stats["wins"] / total if total else 0.0,
        "game/loss_rate": stats["losses"] / total if total else 0.0,
        "game/tie_rate": stats["ties"] / total if total else 0.0,
        "game/elo_rating": hannibal_elo,
        "game/time": metrics["game_time"],
        "stats/total_wins": stats["wins"],
        "stats/total_losses": stats["losses"],
        "stats/total_ties": stats["ties"],
        "training/round": round_num,
        # The stage this game was played in; a promotion shows from the next round.
        "curriculum/stage": stage_index,
        "curriculum/games_in_stage": curriculum.games_in_stage,
        "curriculum/shaping_scale": stage.shaping_scale,
        "curriculum/ent_coef": stage.ent_coef,
        "curriculum/snapshots": len(curriculum.snapshots),
    }
    gate_win_rate = curriculum.gate_win_rate()
    if gate_win_rate is not None:
        values["curriculum/gate_win_rate"] = gate_win_rate
        values["curriculum/gate_games"] = curriculum.gate_games()
    values.update(_recent_winrate_metrics("game", recent_results))
    values.update(_recent_winrate_metrics("game", recent_selfplay_results, label="selfplay"))

    for group, keys in (
        ("economic", ("mineral_collection_efficiency", "vespene_collection_efficiency",
                      "idle_worker_time", "idle_production_time")),
        ("military", ("total_damage_dealt", "total_damage_taken", "damage_ratio", "kill_value_ratio")),
        ("resources", ("total_resources_collected", "total_resources_spent", "resource_spending_rate")),
        ("production", ("total_unit_value", "total_structure_value", "total_value_created",
                        "value_lost_units", "value_lost_structures", "net_value_retained")),
        ("composition", ("workers", "army_count", "structure_count", "supply_army",
                         "supply_workers", "supply_economy", "supply_technology")),
    ):
        for key in keys:
            values[f"{group}/{key}"] = metrics[group][key]
    for key, value in metrics.get("cumulative", {}).items():
        values[f"cumulative/{key}"] = value
    for key, value in scores.items():
        values[f"performance/{key}"] = value
    values.update(agent_stats)
    return values


def _open_tracker(config, state, agent, rounds):
    """The alag run this training line logs to, one step per round.

    Resuming from a training state continues the run it names. Otherwise a new run
    starts, and alag adds -2, -3... to the name if it's taken. main() saves the run's
    name in the training state for the next resume.
    """
    settings = config.get("logging", {})
    unknown = sorted(set(settings) - set(LOGGING_DEFAULTS))
    if unknown:
        raise ValueError(f"{TRAIN_CONFIG_PATH.name}, [logging]: unknown settings {unknown}")
    settings = {**LOGGING_DEFAULTS, **settings}
    run_config = {"arch_version": ARCH_VERSION, "agent": agent.hyperparameters(), **config}
    resumed = state.get("alag_experiment")
    tracker = ALAG(
        settings["group"],
        resumed or settings["experiment"],
        config=run_config,
        root=settings["root"],
        resume=resumed is not None,
        total_steps=rounds,
        stall_after=60 * float(settings["stall_after_minutes"]),
        system_metrics=bool(settings["system_metrics"]),
    )
    if resumed is not None:
        tracker.add_config(run_config)  # a resumed run keeps its first config otherwise
    return tracker


def main():
    global should_stop

    should_stop = False
    config = _load_config()
    training = config.get("training", {})
    rounds = int(training.get("rounds", 3000))
    save_every = max(1, int(training.get("save_every", 10)))
    curriculum = Curriculum.from_config(config, scripted_bots=SCRIPTED_BOTS, action_names=ACTION_IDS)
    stage_maps = _stage_maps(curriculum)

    CHKPT_DIR.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGINT, signal_handler)

    state = _load_training_state() or {}
    v = int(state.get("version", 1))
    elo_ratings = state.get("elo_ratings") or _load_elo_ratings()
    recent_results = _load_recent_windows(state.get("recent_results"), RECENT_WINRATE_WINDOWS)
    recent_selfplay_results = _load_recent_windows(
        state.get("recent_selfplay_results"), RECENT_SELFPLAY_WINDOWS
    )
    stats = state.get("stats") or {"wins": 0, "ties": 0, "losses": 0}
    rng = random.Random()
    if state.get("rng_state"):
        rng.setstate(_deserialize_rng_state(state["rng_state"]))
    round_num = int(state.get("round_num", 0))
    if state.get("curriculum"):
        curriculum.load_state_dict(state["curriculum"])

    hannibal_agent = StarAgent(
        train_mode=True,
        name="Hannibal",
        use_critic=True,
        normalize_returns=True,
        compile_model=True,
    )
    hannibal = Bot(Race.Zerg, hannibal_agent, name="Hannibal")

    checkpoint_paths = _find_checkpoints()
    # Never overwrite a snapshot: the next one is numbered after the highest on disk.
    v = max([v] + [_checkpoint_version(path) or 0 for path in checkpoint_paths])
    current_checkpoint = Path(state["checkpoint_path"]) if state.get("checkpoint_path") else None
    if current_checkpoint is not None and not current_checkpoint.exists():
        logger.warning(f"Saved checkpoint {current_checkpoint} is missing; using the latest snapshot")
        current_checkpoint = None
    if current_checkpoint is None and checkpoint_paths:
        current_checkpoint = checkpoint_paths[-1]
    if current_checkpoint is not None:
        hannibal_agent.load_checkpoint(current_checkpoint, load_optimizer=True, load_scheduler=True)
        logger.info(f"Resuming from {current_checkpoint.name}")
    else:
        current_checkpoint = CHKPT_DIR / f"hannibal_v{v}.pt"
        hannibal_agent.save_checkpoint(current_checkpoint)
        checkpoint_paths = [current_checkpoint]
        logger.info("Starting from scratch")

    # Self-play pool: snapshots still on disk; a fresh run starts with every snapshot.
    curriculum.snapshots = [name for name in curriculum.snapshots if (CHKPT_DIR / name).exists()]
    if not curriculum.snapshots:
        for path in checkpoint_paths:
            curriculum.add_snapshot(path.name)
    elo_ratings.setdefault(hannibal.name, ELO_INITIAL)
    logger.info(
        f"Curriculum stage {curriculum.stage_index + 1}/{len(curriculum.stages)}: "
        f"{curriculum.stage.name} ({curriculum.games_in_stage} games played in it)"
    )

    scipio_agent = StarAgent(
        train_mode=False,
        name="Scipio",
        compile_model=True,
    )
    scipio = Bot(Race.Zerg, scipio_agent, name="Scipio")

    tracker = _open_tracker(config, state, hannibal_agent, rounds)
    tracker.tag(curriculum.stage.name)  # the run's tags list the stages it has reached
    logger.info(f"Logging to {tracker.path}")

    start_round = round_num + 1
    for round_num in range(start_round, rounds + 1):
        if should_stop:
            logger.info("Stopping after current round completes.")
            break

        stage_index = curriculum.stage_index
        stage = curriculum.stage
        hannibal_agent.set_round_number(round_num)
        hannibal_agent.apply_curriculum(
            shaping_scale=stage.shaping_scale,
            ent_coef=stage.ent_coef,
            locked_actions=stage.locked_actions,
        )
        matchup = curriculum.sample(rng)
        map_name = rng.choice(stage_maps[stage.name])
        opponent = _make_opponent(matchup, scipio_agent, scipio)

        hannibal_elo = elo_ratings.get(hannibal.name, ELO_INITIAL)
        opponent_elo = elo_ratings.get(matchup.name, ELO_INITIAL)
        logger.info(
            f"Round {round_num}/{rounds} [{stage.name}] hannibal vs {matchup.name} on {map_name} "
            f"(ELO: {hannibal_elo:.0f} vs {opponent_elo:.0f})"
        )
        result = _play_game(map_name, [hannibal, opponent], stage.time_limit_minutes * 60)
        if result is None:
            # Drop the unfinished episode so its steps are not joined to the next game's.
            hannibal_agent.rollout_buffer.reset()
            agent_stats = hannibal_agent.pop_stats()  # PPO updates made before the crash
            if agent_stats:
                tracker.log(agent_stats, step=round_num)
            tracker.event("game crashed", step=round_num, opponent=matchup.name, map=map_name)
            continue
        logger.info(f"Result: {result}")

        elo_ratings[hannibal.name] = update_elo(hannibal_elo, opponent_elo, result)
        elo_ratings[matchup.name] = update_elo(opponent_elo, hannibal_elo, 1 - result)
        if result == 1:
            stats["wins"] += 1
        elif result == 0:
            stats["losses"] += 1
        else:
            stats["ties"] += 1
        _update_recent_windows(recent_results, result)
        if matchup.spec.kind == "self":
            _update_recent_windows(recent_selfplay_results, result)

        promoted = curriculum.record(matchup, result)
        if promoted:
            logger.info(
                f"Passed stage {stage.name!r}; moving to stage {curriculum.stage_index + 1}/"
                f"{len(curriculum.stages)}: {curriculum.stage.name!r}"
            )
            tracker.event("promoted", step=round_num, passed=stage.name, stage=curriculum.stage.name)
            tracker.tag(curriculum.stage.name)

        metrics = hannibal_agent.get_performance_metrics()
        scores = evaluate_agent(metrics)
        logger.info(f"Performance: {scores}")
        tracker.log(_round_metrics(
            round_num, metrics, scores, hannibal_agent.pop_stats(), stats, elo_ratings[hannibal.name],
            recent_results, recent_selfplay_results, curriculum, stage_index,
        ), step=round_num)
        figure = plot_radar_chart(scores)
        tracker.log_image("performance/radar", figure, step=round_num)
        plt.close(figure)

        # Snapshots double as self-play opponents. One is also saved when a stage is
        # passed (its graduate joins the pool) and before stopping.
        if round_num % save_every == 0 or promoted or should_stop:
            v += 1
            current_checkpoint = CHKPT_DIR / f"hannibal_v{v}.pt"
            hannibal_agent.save_checkpoint(current_checkpoint)
            elo_ratings[current_checkpoint.name] = elo_ratings[hannibal.name]
            curriculum.add_snapshot(current_checkpoint.name)
            snapshot_scores = {"version": v, "elo": round(elo_ratings[hannibal.name], 1)}
            selfplay_recent = recent_selfplay_results.get(SELFPLAY_SAVE_WINDOW)
            if selfplay_recent and len(selfplay_recent) >= SELFPLAY_SAVE_WINDOW:
                snapshot_scores["selfplay_win_rate"] = _win_rate_from_results(selfplay_recent)
            tracker.checkpoint(current_checkpoint, step=round_num, **snapshot_scores)
            _save_elo_ratings(elo_ratings)

        _save_training_state(
            round_num=round_num,
            v=v,
            stats=stats,
            elo_ratings=elo_ratings,
            recent_results=recent_results,
            recent_selfplay_results=recent_selfplay_results,
            rng=rng,
            checkpoint_path=current_checkpoint,
            curriculum=curriculum,
            alag_experiment=tracker.experiment,
        )
        if should_stop:
            logger.info("Paused training and saved checkpoint.")
            break

    final_checkpoint = CHKPT_DIR / "hannibal_final.pt"
    hannibal_agent.save_checkpoint(final_checkpoint)
    tracker.checkpoint(final_checkpoint)
    tracker.close()


if __name__ == "__main__":
    main()
