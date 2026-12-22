"""Train Hannibal from scratch, following the curriculum in train.toml.

Each round plays one game against an opponent the current curriculum stage picks (see
hannibal/curriculum.py); StarAgent trains with PPO during and after the game. Several games
are played at a time ([training] parallel_games), all training one network (see
StarAgent.share_learner and hannibal/games.py). Results feed the Elo ratings, the
stage's promotion check and prioritized self-play. Each round's metrics, snapshots and
promotions are logged to an alag run (see [logging] in train.toml; run `alag` to open
the viewer). Press Ctrl+C to stop: the games in progress finish, a checkpoint and the
training state are saved, and the next run resumes from them, logging to the same alag
run. Press it again to end the games at once.
"""

import asyncio
import base64
import json
import logging
import pickle
import random
import signal
import tomllib
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from alag import ALAG
from sc2.data import Race, Result
from sc2.player import Bot

from hannibal.curriculum import LADDER_MAPS, Curriculum, Matchup, Stage, builtin_name
from hannibal.evaluation import evaluate_agent, plot_radar_chart, update_elo
from hannibal.game_process import make_opponent
from hannibal.games import allow_concurrent_games, kill_all_games, play_game
from hannibal.handover import Handovers
from opponents import SCRIPTED_BOTS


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


logger = logging.getLogger("train")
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


def _load_config():
    with TRAIN_CONFIG_PATH.open("rb") as f:
        return tomllib.load(f)


# [model] in train.toml: which architecture trains. 4 is the arch4 PPO bot (StarAgent,
# from scratch); 5 is the command network (hannibal/rl5.py), which starts from the
# imitation checkpoint init_from and plays the scripted teachers as opponents too.
MODEL = dict(_load_config().get("model", {}))
_unknown_model = sorted(set(MODEL) - {"arch", "init_from", "run"})
if _unknown_model:
    raise ValueError(f"{TRAIN_CONFIG_PATH.name}, [model]: unknown settings {_unknown_model}")
if int(MODEL.get("arch", 4)) == 5:
    from hannibal.rl5 import ACTION_NAMES, ARCH_VERSION
    from hannibal.rl5 import CommandAgent as AgentClass
    from hannibal.teachers import TEACHERS
    if not MODEL.get("init_from"):
        raise ValueError(f"{TRAIN_CONFIG_PATH.name}, [model]: arch 5 needs init_from, the imitation checkpoint")
else:
    from hannibal.agent import ARCH_VERSION
    from hannibal.agent import StarAgent as AgentClass
    from hannibal.scaffold import ACTION_IDS as ACTION_NAMES
    TEACHERS = {}  # pyright: ignore[reportConstantRedefinition]


def _make_agent(**kwargs):
    """A StarAgent or a CommandAgent, by [model] arch."""
    if ARCH_VERSION == 5:
        kwargs["init_from"] = MODEL["init_from"]
    return AgentClass(**kwargs)

# Each model architecture trains its own line: old checkpoints can't be loaded into a
# new architecture, and Elo/round history from one line doesn't carry to the next.
RUN = MODEL.get("run", "")
if RUN and not RUN.replace("_", "").isalnum():
    raise ValueError("model.run must be an alphanumeric run name")
LINE = f"arch{ARCH_VERSION}" + (f"_{RUN}" if RUN else "")
CHKPT_DIR = Path("checkpoints") / LINE
MAPS_DIR = Path("StarCraftII/maps")
ELO_RATINGS_PATH = Path(f"elo_ratings_{LINE}.json")
TRAINING_STATE_PATH = Path(f"training_state_{LINE}.json")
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


should_stop = False

def signal_handler(signum, frame):
    """First Ctrl+C: finish the games in progress, then save and stop. Second: end the
    games now and quit, without saving what they played."""
    del signum, frame
    global should_stop
    if should_stop:
        logger.warning("Second Ctrl+C: ending the games now")
        kill_all_games()            # games in processes of their own end when this one does
        raise KeyboardInterrupt
    logger.warning("Received Ctrl+C, finishing the games in progress then stopping (Ctrl+C again to quit now)...")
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
    milestones,
    results_by_opponent=None,
    handovers=None,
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
        "milestones": sorted(milestones),
        "results_by_opponent": {label: list(results) for label, results in (results_by_opponent or {}).items()},
        "handovers": handovers or {},
    }
    with TRAINING_STATE_PATH.open("w") as f:
        json.dump(state, f, indent=2, sort_keys=True)


def _load_training_state():
    if not TRAINING_STATE_PATH.exists():
        return None
    with TRAINING_STATE_PATH.open("r") as f:
        return json.load(f)


# The [ppo] settings of train.toml, passed to the agent as they are.
PPO_SETTINGS = (
    "lr", "lam", "target_kl", "clip_range", "max_grad_norm", "ppo_epochs", "vf_coef",
    "lr_schedule", "lr_total_updates", "precision", "rollout_size", "minibatch_size",
)
if ARCH_VERSION == 5:
    PPO_SETTINGS += ("seq_len",  # pyright: ignore[reportConstantRedefinition]
                      "kl_coef_start", "kl_coef_end", "kl_decay_updates", "critic_warmup_updates",
                     "free_style_fraction")


def _ppo_settings(config) -> dict[str, Any]:
    ppo = dict(config.get("ppo", {}))
    unknown = sorted(set(ppo) - set(PPO_SETTINGS))
    if unknown:
        raise ValueError(f"{TRAIN_CONFIG_PATH.name}, [ppo]: unknown settings {unknown}; expected {list(PPO_SETTINGS)}")
    return ppo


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


@dataclass
class Slot:
    """One of the games played at a time: a Hannibal that shares the learner's network,
    with its own rollout buffer and LSTM state, and a Scipio for self-play, made the
    first time a self-play game needs it."""

    index: int
    agent: Any
    bot: Bot | None = None      # None if the game runs in a process of its own
    scipio: Bot | None = None


@dataclass
class Game:
    """What a slot's game was started with, for when it ends."""

    matchup: Matchup
    map_name: str
    stage_index: int
    hannibal_elo: float
    opponent_elo: float
    handover: tuple[str, float] | None = None       # a teacher that plays until that minute


def _make_opponent(matchup: Matchup, slot: Slot):
    if matchup.spec.kind != "self":
        return make_opponent(matchup)
    assert matchup.checkpoint is not None
    if slot.scipio is None:
        scipio_agent = _make_agent(train_mode=False, name="Scipio", compile_model=True)
        slot.scipio = Bot(Race.Zerg, scipio_agent, name="Scipio")
    scipio_agent = slot.scipio.ai
    assert isinstance(scipio_agent, AgentClass)
    scipio_agent.load_checkpoint(CHKPT_DIR / matchup.checkpoint, load_optimizer=False, load_scheduler=False)
    return slot.scipio


def _clock(minute: float) -> str:
    return f"{int(minute)}:{int(minute % 1 * 60):02d}"


def _opening(game: Game) -> str:
    return f" {game.handover[0]} until {_clock(game.handover[1])}" if game.handover else ""


async def _play_game(map_name, players, time_limit_seconds):
    """Hannibal's score: 1 win, 0.5 tie or timeout, 0 loss; None if the game crashed."""
    try:
        result = await play_game(map_name, players, time_limit_seconds)
    except Exception:
        logger.exception("The game failed; it is not counted")
        return None
    if result == Result.Victory:
        return 1.0
    if result == Result.Defeat:
        return 0.0
    return 0.5


def _round_metrics(round_num, metrics, scores, agent_stats, stats, hannibal_elo, recent_results,
                   recent_selfplay_results, curriculum, stage_index, gamma=None):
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
    if gamma is not None:
        values["curriculum/gamma"] = gamma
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


# Which way is better, for the viewer's results table (alag guesses only names like loss).
METRIC_GOALS = {
    "game/win_rate": "max",
    "game/win_rate_last_20": "max",
    "game/elo_rating": "max",
    "curriculum/stage": "max",
    "curriculum/gate_win_rate": "max",
    "env/final_potential": "max",
    "env/trade_balance": "max",
    "ppo/explained_var": "max",
    "ppo/value_loss": "min",
}
# Charts that read better together; the "win rate" one is the run's headline.
METRIC_OVERLAYS = {
    "win rate": ["game/win_rate_last_10", "game/win_rate_last_20", "curriculum/gate_win_rate"],
    "results": ["game/win_rate", "game/loss_rate", "game/tie_rate"],
    "self-play win rate": ["game/selfplay_win_rate_last_5", "game/selfplay_win_rate_last_10"],
    "performance": [f"performance/{name}_score" for name in ("economic", "military", "macro", "production")],
    "explained variance": ["ppo/explained_var", "ppo/explained_var_rollout"],
    "PPO losses": ["ppo/policy_loss", "ppo/value_loss", "ppo/entropy"],
}
PINNED_CHARTS = ["win rate", "curriculum/stage", "game/elo_rating"]
# training/round is the step itself; the totals repeat what the rates show.
HIDDEN_CHARTS = ["training/round", "stats/total_wins", "stats/total_losses", "stats/total_ties"]
# A view per question: is it winning, and is PPO healthy?
METRIC_VIEWS = {
    "progress": ["win rate", "curriculum/stage", "game/elo_rating", "self-play win rate",
                 "env/final_potential", "env/trade_balance", "game/time"],
    "learning": ["PPO losses", "explained variance", "ppo/approx_kl", "ppo/clip_frac",
                 "ppo/grad_norm", "ppo/learning_rate", "curriculum/gamma", "curriculum/ent_coef"],
}


# Per-opponent charts: every game's result (1 win, 0.5 tie, 0 loss) at its round, and
# the win rate over the last OPPONENT_WINDOW games against that opponent.
OPPONENT_WINDOW = 20
RESULTS_BY_OPPONENT = "results by opponent"
WIN_RATE_BY_OPPONENT = "win rate by opponent"


def _opponent_label(matchup) -> str:
    """The name a game's opponent is charted under: self-play snapshots are one."""
    return "self-play" if matchup.spec.kind == "self" else matchup.name


def _opponent_labels(curriculum) -> list[str]:
    """Every opponent name the curriculum can play, in stage order."""
    labels = []
    for stage in curriculum.stages:
        for spec in stage.opponents:
            if spec.kind == "passive":
                names = ["Passive"]
            elif spec.kind == "builtin":
                names = [builtin_name(spec)]
            elif spec.kind == "scripted":
                names = list(curriculum.scripted_bots) if spec.bot == "any" else [spec.bot]
            elif spec.kind == "teacher":
                names = [f"teacher_{t}" for t in (curriculum.teachers if spec.bot == "any" else [spec.bot])]
            else:
                names = ["self-play"]
            labels.extend(name for name in names if name not in labels)
    return labels


def _set_up_layout(tracker, opponent_labels=()):
    """The group's chart layout in the viewer. alag keeps it per group and replaces
    entries of the same name, so setting it on every start is harmless."""
    for metric, direction in METRIC_GOALS.items():
        tracker.goal(metric, direction)
    for name, metrics in METRIC_OVERLAYS.items():
        tracker.overlay(name, *metrics, normalize=name == "PPO losses")
    views = dict(METRIC_VIEWS)
    if opponent_labels:
        tracker.overlay(RESULTS_BY_OPPONENT, *(f"vs/{label}" for label in opponent_labels))
        tracker.overlay(WIN_RATE_BY_OPPONENT, *(f"vs_win_rate/{label}" for label in opponent_labels))
        progress = list(views["progress"])
        progress[1:1] = [WIN_RATE_BY_OPPONENT, RESULTS_BY_OPPONENT]
        views["progress"] = progress
    for name, charts in views.items():
        tracker.view(name, *charts)
    tracker.pin(*PINNED_CHARTS)
    tracker.hide(*HIDDEN_CHARTS)


def _open_tracker(config, state, agent, rounds, opponent_labels=()):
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
    _set_up_layout(tracker, opponent_labels)
    return tracker


class Trainer:
    """The training line: ratings, results, curriculum, snapshots and the alag run, kept
    across the games played at a time. start_game and finish_game run between awaits, so
    one game's bookkeeping never interleaves with another's."""

    def __init__(self, config):
        training = config.get("training", {})
        self.rounds = int(training.get("rounds", 3000))
        self.save_every = max(1, int(training.get("save_every", 10)))
        self.parallel_games = int(training.get("parallel_games", 1))
        if self.parallel_games < 1:
            raise ValueError(f"{TRAIN_CONFIG_PATH.name}, [training]: parallel_games must be at least 1")
        # Games against another bot run at most this many at a time: they take a second SC2.
        self.max_bot_games = int(training.get("max_bot_games", self.parallel_games))
        self.playing: dict[int, Matchup] = {}           # each slot's latest opponent
        self.curriculum = Curriculum.from_config(
            config, scripted_bots=SCRIPTED_BOTS, action_names=ACTION_NAMES, teachers=TEACHERS
        )
        self.stage_maps = _stage_maps(self.curriculum)

        CHKPT_DIR.mkdir(parents=True, exist_ok=True)
        state = _load_training_state() or {}
        self.v = int(state.get("version", 1))
        self.elo_ratings = state.get("elo_ratings") or _load_elo_ratings()
        self.recent_results = _load_recent_windows(state.get("recent_results"), RECENT_WINRATE_WINDOWS)
        self.recent_selfplay_results = _load_recent_windows(
            state.get("recent_selfplay_results"), RECENT_SELFPLAY_WINDOWS
        )
        self.stats = state.get("stats") or {"wins": 0, "ties": 0, "losses": 0}
        self.rng = random.Random()
        if state.get("rng_state"):
            self.rng.setstate(_deserialize_rng_state(state["rng_state"]))
        self.round_num = int(state.get("round_num", 0))
        if state.get("curriculum"):
            self.curriculum.load_state_dict(state["curriculum"])
        elif training.get("start_stage"):
            names = [stage.name for stage in self.curriculum.stages]
            if training["start_stage"] not in names:
                raise ValueError(f"{TRAIN_CONFIG_PATH.name}, [training]: start_stage must be one of {names}")
            self.curriculum.stage_index = names.index(training["start_stage"])
        self.handovers = Handovers.from_config(config, TEACHERS)
        if self.handovers and not training.get("actor_processes"):
            raise ValueError(f"{TRAIN_CONFIG_PATH.name}: [handover] needs [training] actor_processes")
        if self.handovers and state.get("handovers"):
            self.handovers.load_state_dict(state["handovers"])
        # Firsts already marked on the charts ("played:<opponent>", "beat:<opponent>").
        self.milestones = set(state.get("milestones", []))
        # The last OPPONENT_WINDOW results against each opponent, for vs_win_rate/*.
        self.results_by_opponent = {
            label: deque(results, maxlen=OPPONENT_WINDOW)
            for label, results in state.get("results_by_opponent", {}).items()
        }

        ppo = _ppo_settings(config)
        self.learner = _make_agent(
            train_mode=True,
            name="Hannibal",
            use_critic=True,
            normalize_returns=True,
            compile_model=True,
            **ppo,
        )
        self._load_or_start_checkpoint(state)
        self.remote: Any = None
        if training.get("actor_processes", False):
            # Each game in a process of its own (hannibal/actors.py).
            if ARCH_VERSION != 5:
                raise ValueError(f"{TRAIN_CONFIG_PATH.name}, [training]: actor_processes needs arch 5")
            from hannibal.actors import RemoteGames
            self.remote = RemoteGames(self.learner, self.parallel_games, str(CHKPT_DIR))
            self.slots = [Slot(i, agent) for i, agent in enumerate(self.remote.agents)]
        else:
            # Every slot plays with the learner's network; slot 0 is the learner itself.
            self.slots = [Slot(0, self.learner, Bot(Race.Zerg, self.learner, name="Hannibal"))]
            for index in range(1, self.parallel_games):
                actor = _make_agent(train_mode=True, name="Hannibal", use_critic=True, normalize_returns=True, **ppo)
                actor.share_learner(self.learner)  # pyright: ignore[reportArgumentType]  (same class)
                self.slots.append(Slot(index, actor, Bot(Race.Zerg, actor, name="Hannibal")))
        self.hannibal_name = "Hannibal"
        self.elo_ratings.setdefault(self.hannibal_name, ELO_INITIAL)
        logger.info(
            f"Curriculum stage {self.curriculum.stage_index + 1}/{len(self.curriculum.stages)}: "
            f"{self.curriculum.stage.name} ({self.curriculum.games_in_stage} games played in it); "
            f"{self.parallel_games} game(s) at a time"
        )

        self.tracker = _open_tracker(config, state, self.learner, self.rounds, _opponent_labels(self.curriculum))
        self.tracker.tag(self.curriculum.stage.name)  # the run's tags list the stages it has reached
        self.tracker.event(
            "resumed" if state else "started",
            step=self.round_num,
            checkpoint=self.current_checkpoint.name,
            stage=self.curriculum.stage.name,
            parallel_games=self.parallel_games,
        )
        logger.info(f"Logging to {self.tracker.path}")
        self.consecutive_failures = 0
        self.games_started = 0
        self.last_snapshot_round = self.round_num

    def _load_or_start_checkpoint(self, state):
        checkpoint_paths = _find_checkpoints()
        # Never overwrite a snapshot: the next one is numbered after the highest on disk.
        self.v = max([self.v] + [_checkpoint_version(path) or 0 for path in checkpoint_paths])
        current = Path(state["checkpoint_path"]) if state.get("checkpoint_path") else None
        if current is not None and not current.exists():
            logger.warning(f"Saved checkpoint {current} is missing; using the latest snapshot")
            current = None
        if current is None and checkpoint_paths:
            current = checkpoint_paths[-1]
        if current is not None:
            self.learner.load_checkpoint(current, load_optimizer=True, load_scheduler=True)
            logger.info(f"Resuming from {current.name}")
        else:
            current = CHKPT_DIR / f"hannibal_v{self.v}.pt"
            self.learner.save_checkpoint(current)
            checkpoint_paths = [current]
            if ARCH_VERSION == 5:
                logger.info(f"Starting from the imitation weights in {MODEL['init_from']}")
            else:
                logger.info("Starting from scratch")
        self.current_checkpoint = current
        # Self-play pool: snapshots still on disk; a fresh run starts with every snapshot.
        self.curriculum.snapshots = [
            name for name in self.curriculum.snapshots if (CHKPT_DIR / name).exists()
        ]
        if not self.curriculum.snapshots:
            for path in checkpoint_paths:
                self.curriculum.add_snapshot(path.name)

    async def run(self):
        if self.remote:
            self.remote.start()
        await asyncio.gather(*(self._play_games(slot) for slot in self.slots))
        if self.remote:
            await self.remote.close()
        if self.round_num >= self.rounds:
            self.tracker.event("finished", step=self.round_num, stage=self.curriculum.stage.name,
                               elo=round(self.elo_ratings[self.hannibal_name], 1))
        if should_stop:
            if self.last_snapshot_round != self.round_num:
                self._save_snapshot()
                self._save_state()
            self.tracker.event("stopped", step=self.round_num, checkpoint=self.current_checkpoint.name)
            logger.info("Paused training and saved checkpoint.")
        final_checkpoint = CHKPT_DIR / "hannibal_final.pt"
        self.learner.save_checkpoint(final_checkpoint)
        self.tracker.checkpoint(final_checkpoint)
        self.tracker.close()

    async def _play_games(self, slot: Slot):
        """One slot's games, one after another, until the rounds are played or Ctrl+C."""
        if slot.index:
            # Start the slots a few seconds apart, so their PPO updates and game ends
            # don't keep falling on the same moment.
            await asyncio.sleep(5 * slot.index)
        while not should_stop and self.round_num + self.games_started < self.rounds:
            self.games_started += 1
            game = self.start_game(slot)
            time_limit = self.curriculum.stages[game.stage_index].time_limit_minutes * 60
            if self.remote:
                result = await slot.agent.play(game.matchup, game.map_name, time_limit, game.handover)
            else:
                assert slot.bot is not None
                players = [slot.bot, _make_opponent(game.matchup, slot)]
                result = await _play_game(game.map_name, players, time_limit)
            self.games_started -= 1
            self.finish_game(slot, game, result)

    def start_game(self, slot: Slot) -> Game:
        stage = self.curriculum.stage
        slot.agent.set_round_number(self.round_num + 1)
        slot.agent.apply_curriculum(
            shaping_scale=stage.shaping_scale,
            ent_coef=stage.ent_coef,
            locked_actions=stage.locked_actions,
            gamma=stage.gamma,
        )
        bot_games = sum(m.spec.kind != "builtin" for i, m in self.playing.items() if i != slot.index)
        matchup = self.curriculum.sample(self.rng, bots=bot_games < self.max_bot_games)
        self.playing[slot.index] = matchup
        map_name = self.rng.choice(self.stage_maps[stage.name])
        game = Game(
            matchup=matchup,
            map_name=map_name,
            stage_index=self.curriculum.stage_index,
            hannibal_elo=self.elo_ratings.get(self.hannibal_name, ELO_INITIAL),
            opponent_elo=self.elo_ratings.get(matchup.name, ELO_INITIAL),
            handover=self.handovers.sample(self.rng) if self.handovers and matchup.spec.kind != "self" else None,
        )
        logger.info(
            f"Slot {slot.index + 1}: [{stage.name}] hannibal vs {matchup.name} on {map_name} "
            f"(ELO: {game.hannibal_elo:.0f} vs {game.opponent_elo:.0f}){_opening(game)}"
        )
        return game

    def finish_game(self, slot: Slot, game: Game, result: float | None):
        # Rounds are numbered as games end, so the alag steps keep increasing.
        agent = slot.agent
        if result is None:
            # Drop the unfinished game so its steps are not joined to the next game's;
            # the finished games before it stay in the buffer.
            agent.rollout_buffer.drop_unfinished()
            agent_stats = agent.pop_stats()  # PPO updates made before the crash
            if agent_stats:
                self.tracker.log(agent_stats, step=self.round_num)
            self.tracker.event("game crashed", step=self.round_num, opponent=game.matchup.name, map=game.map_name)
            self.consecutive_failures += 1
            if self.consecutive_failures >= 3:
                raise RuntimeError("Three consecutive game failures; stopping to prevent a retry loop")
            return
        self.consecutive_failures = 0
        self.round_num += 1
        round_num = self.round_num
        stage = self.curriculum.stages[game.stage_index]
        if game.handover:
            self._finish_handover(slot, game, result)
            return
        logger.info(f"Round {round_num}/{self.rounds}, slot {slot.index + 1} vs {game.matchup.name}: {result}")

        # Ratings move from where they are now; other games may have moved them since
        # this one started.
        hannibal_elo = self.elo_ratings.get(self.hannibal_name, ELO_INITIAL)
        opponent_elo = self.elo_ratings.get(game.matchup.name, ELO_INITIAL)
        self.elo_ratings[self.hannibal_name] = update_elo(hannibal_elo, opponent_elo, result)
        self.elo_ratings[game.matchup.name] = update_elo(opponent_elo, hannibal_elo, 1 - result)
        if result == 1:
            self.stats["wins"] += 1
        elif result == 0:
            self.stats["losses"] += 1
        else:
            self.stats["ties"] += 1
        _update_recent_windows(self.recent_results, result)
        if game.matchup.spec.kind == "self":
            _update_recent_windows(self.recent_selfplay_results, result)
        self._mark_firsts(game, result, round_num)

        # A game started before a promotion was played under the old stage's settings
        # and opponents: it doesn't count toward the new stage.
        promoted = False
        if game.stage_index == self.curriculum.stage_index:
            promoted = self.curriculum.record(game.matchup, result)
        else:
            self.tracker.text(
                f"Round {round_num}: a {stage.name} game vs {game.matchup.name} ended after the "
                f"promotion to {self.curriculum.stage.name}; it doesn't count toward the new stage",
                step=round_num,
            )
        if promoted:
            self._report_promotion(stage, round_num)

        label = _opponent_label(game.matchup)
        recent = self.results_by_opponent.setdefault(label, deque(maxlen=OPPONENT_WINDOW))
        recent.append(1.0 if result == 1 else 0.0)
        by_opponent = {f"vs/{label}": result, f"vs_win_rate/{label}": sum(recent) / len(recent)}

        metrics = agent.get_performance_metrics()
        scores = evaluate_agent(metrics)
        logger.info(f"Performance: {scores}")
        self.tracker.log(by_opponent | _round_metrics(
            round_num, metrics, scores, agent.pop_stats(), self.stats, self.elo_ratings[self.hannibal_name],
            self.recent_results, self.recent_selfplay_results, self.curriculum, game.stage_index,
            gamma=agent.gamma,
        ), step=round_num)
        figure = plot_radar_chart(scores)
        self.tracker.log_image("performance/radar", figure, step=round_num)
        plt.close(figure)

        # Snapshots double as self-play opponents. One is also saved when a stage is
        # passed (its graduate joins the pool); run() saves one before stopping.
        if round_num % self.save_every == 0 or promoted:
            self._save_snapshot()
        self._save_state()

    def _finish_handover(self, slot: Slot, game: Game, result: float):
        """A game a teacher opened moves its slider. Ratings, win rates and promotions are for
        the games the model plays alone."""
        assert self.handovers is not None and game.handover is not None
        teacher, minute = game.handover
        logger.info(f"Round {self.round_num}/{self.rounds}, slot {slot.index + 1},{_opening(game)}, "
                    f"vs {game.matchup.name}: {result}")
        stats = {k.replace("env/", "handover_env/", 1): v for k, v in slot.agent.pop_stats().items()}
        if slot.agent.model_steps:
            moved = self.handovers.record(teacher, minute, result)
            stats[f"handover/{teacher}_result"] = result
            if moved is not None:
                logger.info(f"Handover of {teacher} moves to {_clock(moved)}")
                self.tracker.event("handover moved", step=self.round_num, teacher=teacher, minute=moved)
        else:
            stats = {k: v for k, v in stats.items() if not k.startswith("handover_env/")}   # it never took over
        self.tracker.log(stats | self.handovers.metrics(), step=self.round_num)
        if self.round_num % self.save_every == 0:
            self._save_snapshot()
        self._save_state()

    def _mark_firsts(self, game: Game, result: float, round_num: int):
        """Events for the first game against an opponent and the first win over it.
        Snapshots count as one opponent, "self-play"; each is beaten only once anyway."""
        opponent = "self-play" if game.matchup.spec.kind == "self" else game.matchup.name
        details = {"opponent": opponent, "map": game.map_name, "stage": self.curriculum.stages[game.stage_index].name}
        if f"played:{opponent}" not in self.milestones:
            self.milestones.add(f"played:{opponent}")
            self.tracker.event("first game vs", step=round_num, result=result, **details)
        if result == 1 and f"beat:{opponent}" not in self.milestones:
            self.milestones.add(f"beat:{opponent}")
            self.tracker.event("first win vs", step=round_num, **details)
            logger.info(f"First win against {opponent}")

    def _report_promotion(self, passed: Stage, round_num: int):
        stage = self.curriculum.stage
        logger.info(
            f"Passed stage {passed.name!r}; moving to stage {self.curriculum.stage_index + 1}/"
            f"{len(self.curriculum.stages)}: {stage.name!r}"
        )
        unlocked = sorted(set(passed.locked_actions) - set(stage.locked_actions))
        self.tracker.event(
            "promoted",
            step=round_num,
            passed=passed.name,
            stage=stage.name,
            games_taken=self.curriculum.last_promotion.get("games"),
            gate_win_rate=self.curriculum.last_promotion.get("gate_win_rate"),
            shaping_scale=stage.shaping_scale,
            ent_coef=stage.ent_coef,
            gamma=stage.gamma,
            time_limit_minutes=stage.time_limit_minutes,
            unlocked_actions=unlocked,
        )
        self.tracker.tag(stage.name)

    def _save_snapshot(self):
        self.v += 1
        self.current_checkpoint = CHKPT_DIR / f"hannibal_v{self.v}.pt"
        self.learner.save_checkpoint(self.current_checkpoint)
        self.elo_ratings[self.current_checkpoint.name] = self.elo_ratings[self.hannibal_name]
        self.curriculum.add_snapshot(self.current_checkpoint.name)
        snapshot_scores = {"version": self.v, "elo": round(self.elo_ratings[self.hannibal_name], 1)}
        selfplay_recent = self.recent_selfplay_results.get(SELFPLAY_SAVE_WINDOW)
        if selfplay_recent and len(selfplay_recent) >= SELFPLAY_SAVE_WINDOW:
            snapshot_scores["selfplay_win_rate"] = _win_rate_from_results(selfplay_recent)
        self.tracker.checkpoint(self.current_checkpoint, step=self.round_num, **snapshot_scores)
        _save_elo_ratings(self.elo_ratings)
        self.last_snapshot_round = self.round_num

    def _save_state(self):
        _save_training_state(
            round_num=self.round_num,
            v=self.v,
            stats=self.stats,
            elo_ratings=self.elo_ratings,
            recent_results=self.recent_results,
            recent_selfplay_results=self.recent_selfplay_results,
            rng=self.rng,
            checkpoint_path=self.current_checkpoint,
            curriculum=self.curriculum,
            alag_experiment=self.tracker.experiment,
            milestones=self.milestones,
            results_by_opponent=self.results_by_opponent,
            handovers=self.handovers.state_dict() if self.handovers else None,
        )


def main():
    global should_stop

    should_stop = False
    allow_concurrent_games()
    trainer = Trainer(_load_config())
    signal.signal(signal.SIGINT, signal_handler)
    asyncio.run(trainer.run())


if __name__ == "__main__":
    main()
