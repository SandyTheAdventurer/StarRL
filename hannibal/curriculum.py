"""Training curriculum: how Hannibal learns from scratch, without imitation pretraining.

AlphaStar started by imitating human replays and only then trained in a league. There
are no replays here, so the curriculum orders the experience instead:

1. Opponents get harder stage by stage: an idle bot first (the only lesson is "build an
   army and destroy them before the timeout"), then the built-in AI from VeryEasy up,
   then scripted cheese bots and self-play.
2. A stage is passed by winning: the win rate over the last `window` games against the
   stage's gate opponents. Self-play games never count, since they hover near 50% by
   design; "review" opponents from earlier stages can be marked `gate = false`.
3. Dense reward shaping starts at full strength, while wins are too rare to learn from,
   and is scaled down stage by stage until winning is the objective. The win/loss
   reward itself is never scaled.
4. Tech unlocks with the stages (`locked_actions`), so early exploration is not spent on
   Hive tech before the policy can beat VeryEasy.
5. Self-play draws opponents from past snapshots with prioritized fictitious self-play
   (PFSP, as in AlphaStar's league): opponents the agent still loses to come up more.

The stages live in train.toml. This module only holds the logic and does not import
sc2 or torch, so it can be tested without the game.
"""

from __future__ import annotations

import random
import tomllib
from collections import deque
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DIFFICULTIES = (
    "VeryEasy", "Easy", "Medium", "MediumHard", "Hard", "Harder", "VeryHard",
    "CheatVision", "CheatMoney", "CheatInsane",
)
RACES = ("random", "terran", "zerg", "protoss")
AI_BUILDS = ("random", "rush", "timing", "power", "macro", "air")
OPPONENT_KINDS = ("passive", "builtin", "scripted", "self", "teacher")
SELF_PICKS = ("pfsp", "latest")
PFSP_WEIGHTINGS = ("hard", "variance", "even")

# Special map entry: every map in a Ladder* folder.
LADDER_MAPS = "ladder"


@dataclass(frozen=True)
class OpponentSpec:
    """One entry of a stage's opponent mix.

    kind:
      passive   an idle bot that never builds or fights (opponents/terran/noop_bot.py)
      builtin   the game's AI at `difficulty`, with `race` and `build`
      scripted  one of the python-sc2 example bots: `bot` is a class name or "any"
      self      a past snapshot of Hannibal: `pick` is "pfsp" or "latest"
    gate: whether results count toward promotion. Always False for self-play.
    """

    kind: str
    weight: float = 1.0
    difficulty: str | None = None
    race: str = "random"
    build: str = "random"
    bot: str = "any"
    pick: str = "pfsp"
    gate: bool = True


@dataclass(frozen=True)
class Stage:
    name: str
    opponents: tuple[OpponentSpec, ...]
    maps: tuple[str, ...]
    time_limit_minutes: float
    shaping_scale: float
    ent_coef: float
    locked_actions: tuple[str, ...] = ()
    gamma: float | None = None                # PPO discount; None: the agent's default
    promote_win_rate: float | None = None     # None: stay in this stage
    promote_window: int = 20
    promote_min_games: int = 20


@dataclass(frozen=True)
class Matchup:
    """A sampled opponent: its spec plus the concrete choices made for this game."""

    spec: OpponentSpec
    name: str                     # key for Elo and win records
    race: str                     # resolved for passive; "random" lets the game pick
    bot: str | None = None        # scripted bot class name
    checkpoint: str | None = None # self-play snapshot file name


def builtin_name(spec: OpponentSpec) -> str:
    parts = [spec.difficulty or "?"]
    if spec.race != "random":
        parts.append(spec.race)
    if spec.build != "random":
        parts.append(spec.build)
    return "_".join(parts)


class Curriculum:
    def __init__(
        self,
        stages: Sequence[Stage],
        *,
        pfsp_weighting: str = "hard",
        pfsp_pool_size: int = 30,
        pfsp_memory: float = 20.0,
        scripted_bots: Collection[str] = (),
        action_names: Collection[str] | None = None,
        teachers: Collection[str] = (),
    ):
        if not stages:
            raise ValueError("The curriculum needs at least one stage")
        if pfsp_weighting not in PFSP_WEIGHTINGS:
            raise ValueError(f"pfsp weighting must be one of {PFSP_WEIGHTINGS}, not {pfsp_weighting!r}")
        if pfsp_pool_size < 1:
            raise ValueError("pfsp pool_size must be at least 1")
        if pfsp_memory < 1:
            raise ValueError("pfsp memory must be at least 1 game")
        self.stages: tuple[Stage, ...] = tuple(stages)
        self.pfsp_weighting: str = pfsp_weighting
        self.pfsp_pool_size: int = int(pfsp_pool_size)
        # Records against each opponent decay so that PFSP follows current strength:
        # roughly the last `pfsp_memory` games against an opponent count.
        self.record_decay: float = 1.0 - 1.0 / float(pfsp_memory)
        self.scripted_bots: tuple[str, ...] = tuple(sorted(scripted_bots))
        self.teachers: tuple[str, ...] = tuple(sorted(teachers))   # arch5's scripted teachers
        self._validate(action_names)

        self.stage_index: int = 0
        self.games_in_stage: int = 0
        self._gate_results: deque[float] = deque(maxlen=self.stage.promote_window)
        self.snapshots: list[str] = []                    # self-play pool, oldest first
        self.records: dict[str, tuple[float, float]] = {}  # name -> (decayed score, decayed games)
        self.last_promotion: dict[str, float] = {}

    # ── Construction ─────────────────────────────────────────────────────────

    @classmethod
    def from_toml(cls, path: str | Path, **kwargs: Any) -> Curriculum:
        with open(path, "rb") as f:
            return cls.from_config(tomllib.load(f), **kwargs)

    @classmethod
    def from_config(cls, config: dict[str, Any], **kwargs: Any) -> Curriculum:
        pfsp = dict(config.get("pfsp", {}))
        _check_keys(pfsp, {"weighting", "pool_size", "memory"}, "[pfsp]")
        raw_stages = config.get("stages", [])
        stages = [_parse_stage(raw, i) for i, raw in enumerate(raw_stages)]
        return cls(
            stages,
            pfsp_weighting=pfsp.get("weighting", "hard"),
            pfsp_pool_size=int(pfsp.get("pool_size", 30)),
            pfsp_memory=float(pfsp.get("memory", 20.0)),
            **kwargs,
        )

    def _validate(self, action_names: Collection[str] | None):
        names = [stage.name for stage in self.stages]
        if len(set(names)) != len(names):
            raise ValueError(f"Stage names must be unique: {names}")
        for stage in self.stages:
            where = f"stage {stage.name!r}"
            if not stage.opponents:
                raise ValueError(f"{where}: no opponents")
            if not stage.maps:
                raise ValueError(f"{where}: no maps")
            if stage.time_limit_minutes <= 0:
                raise ValueError(f"{where}: time_limit_minutes must be positive")
            if stage.shaping_scale < 0 or stage.ent_coef < 0:
                raise ValueError(f"{where}: shaping_scale and ent_coef must not be negative")
            if stage.gamma is not None and not 0 < stage.gamma < 1:
                raise ValueError(f"{where}: gamma must be in (0, 1)")
            if stage.promote_win_rate is not None:
                if not 0 < stage.promote_win_rate <= 1:
                    raise ValueError(f"{where}: promote win_rate must be in (0, 1]")
                if stage.promote_window < 1:
                    raise ValueError(f"{where}: promote window must be at least 1")
                if not any(spec.gate for spec in stage.opponents):
                    raise ValueError(f"{where}: promotion needs at least one gate opponent")
            if action_names is not None:
                unknown = sorted(set(stage.locked_actions) - set(action_names))
                if unknown:
                    raise ValueError(f"{where}: unknown locked_actions {unknown}")
            for spec in stage.opponents:
                if spec.kind == "scripted":
                    if not self.scripted_bots:
                        raise ValueError(f"{where}: scripted opponents need a list of scripted bots")
                    if spec.bot != "any" and spec.bot not in self.scripted_bots:
                        raise ValueError(
                            f"{where}: unknown scripted bot {spec.bot!r}; "
                            f"choose from {list(self.scripted_bots)} or 'any'"
                        )
                if spec.kind == "teacher":
                    if not self.teachers:
                        raise ValueError(f"{where}: teacher opponents need a list of teachers")
                    if spec.bot != "any" and spec.bot not in self.teachers:
                        raise ValueError(
                            f"{where}: unknown teacher {spec.bot!r}; choose from {list(self.teachers)} or 'any'"
                        )

    # ── Current stage ────────────────────────────────────────────────────────

    @property
    def stage(self) -> Stage:
        return self.stages[self.stage_index]

    @property
    def is_last_stage(self) -> bool:
        return self.stage_index == len(self.stages) - 1

    def gate_win_rate(self) -> float | None:
        """Wins over gate games in the current window (ties count as non-wins)."""
        if not self._gate_results:
            return None
        return sum(1 for r in self._gate_results if r == 1) / len(self._gate_results)

    def gate_games(self) -> int:
        return len(self._gate_results)

    # ── Opponents ────────────────────────────────────────────────────────────

    def sample(self, rng: random.Random, bots: bool = True) -> Matchup:
        """bots=False picks among the stage's built-in AIs only, if it has any: any other
        opponent is a bot with a StarCraft II of its own."""
        specs = [s for s in self.stage.opponents if s.kind != "self" or self.snapshots]
        if not bots:
            specs = [s for s in specs if s.kind == "builtin"] or specs
        if not specs:
            raise RuntimeError(
                f"Stage {self.stage.name!r} only has self-play opponents, but there are no snapshots yet"
            )
        spec = rng.choices(specs, weights=[s.weight for s in specs])[0]
        return self._resolve(spec, rng)

    def _resolve(self, spec: OpponentSpec, rng: random.Random) -> Matchup:
        if spec.kind == "passive":
            race = spec.race if spec.race != "random" else rng.choice(RACES[1:])
            return Matchup(spec, "Passive", race)
        if spec.kind == "builtin":
            return Matchup(spec, builtin_name(spec), spec.race)
        if spec.kind == "scripted":
            bot = spec.bot if spec.bot != "any" else rng.choice(self.scripted_bots)
            return Matchup(spec, bot, "random", bot=bot)
        if spec.kind == "teacher":
            bot = spec.bot if spec.bot != "any" else rng.choice(self.teachers)
            return Matchup(spec, f"teacher_{bot}", "zerg", bot=bot)
        checkpoint = self.pick_snapshot(spec.pick, rng)
        return Matchup(spec, checkpoint, "zerg", checkpoint=checkpoint)

    def pool(self) -> list[str]:
        return self.snapshots[-self.pfsp_pool_size:]

    def pick_snapshot(self, pick: str, rng: random.Random) -> str:
        pool = self.pool()
        if not pool:
            raise RuntimeError("No snapshots to play against")
        if pick == "latest":
            return pool[-1]
        weights = [self.pfsp_weight(name) for name in pool]
        if sum(weights) <= 0:
            weights = [1.0] * len(pool)
        return rng.choices(pool, weights=weights)[0]

    def win_probability(self, name: str) -> float:
        """Estimated chance of beating `name`, with one prior win and one prior loss."""
        score, games = self.records.get(name, (0.0, 0.0))
        return (score + 1.0) / (games + 2.0)

    def pfsp_weight(self, name: str) -> float:
        p = self.win_probability(name)
        if self.pfsp_weighting == "hard":
            return (1.0 - p) ** 2
        if self.pfsp_weighting == "variance":
            return p * (1.0 - p)
        return 1.0

    def add_snapshot(self, name: str):
        if name not in self.snapshots:
            self.snapshots.append(name)

    # ── Results ──────────────────────────────────────────────────────────────

    def record(self, matchup: Matchup, result: float) -> bool:
        """Count a finished game (1 win, 0.5 tie, 0 loss). Returns True on promotion."""
        if result not in (0, 0.5, 1):
            raise ValueError(f"result must be 0, 0.5 or 1, not {result!r}")
        score, games = self.records.get(matchup.name, (0.0, 0.0))
        self.records[matchup.name] = (
            self.record_decay * score + result,
            self.record_decay * games + 1.0,
        )
        self.games_in_stage += 1
        if matchup.spec.gate:
            self._gate_results.append(result)
        return self._maybe_promote()

    def _maybe_promote(self) -> bool:
        stage = self.stage
        if stage.promote_win_rate is None or self.is_last_stage:
            return False
        if self.games_in_stage < stage.promote_min_games:
            return False
        if len(self._gate_results) < stage.promote_window:
            return False
        rate = self.gate_win_rate()
        if rate is None or rate < stage.promote_win_rate:
            return False
        # How the stage was passed, for the trainer to report: _enter_stage resets both.
        self.last_promotion = {"games": self.games_in_stage, "gate_win_rate": rate}
        self._enter_stage(self.stage_index + 1)
        return True

    def _enter_stage(self, index: int):
        self.stage_index = index
        self.games_in_stage = 0
        self._gate_results = deque(maxlen=self.stage.promote_window)

    # ── Saving ───────────────────────────────────────────────────────────────

    def state_dict(self) -> dict[str, Any]:
        return {
            "stage_index": self.stage_index,
            "stage_name": self.stage.name,
            "games_in_stage": self.games_in_stage,
            "gate_results": list(self._gate_results),
            "snapshots": list(self.snapshots),
            "records": {name: list(rec) for name, rec in self.records.items()},
        }

    def load_state_dict(self, state: dict[str, Any]):
        """Restore progress. The stage is found by name, so train.toml can gain, lose
        or reorder stages between runs; an unknown name falls back to the saved index."""
        names = [stage.name for stage in self.stages]
        name = state.get("stage_name")
        if name in names:
            index = names.index(name)
            same_stage = True
        else:
            index = min(int(state.get("stage_index", 0)), len(self.stages) - 1)
            same_stage = False
        self._enter_stage(index)
        if same_stage:
            self.games_in_stage = int(state.get("games_in_stage", 0))
            self._gate_results.extend(float(r) for r in state.get("gate_results", []))
        self.snapshots = [str(s) for s in state.get("snapshots", [])]
        self.records = {
            str(name): (float(rec[0]), float(rec[1])) for name, rec in state.get("records", {}).items()
        }


# ── TOML parsing ─────────────────────────────────────────────────────────────

_STAGE_KEYS = {
    "name", "opponents", "maps", "time_limit_minutes", "shaping_scale", "ent_coef",
    "locked_actions", "promote", "gamma",
}
_PROMOTE_KEYS = {"win_rate", "window", "min_games"}
_OPPONENT_KEYS = {"kind", "weight", "difficulty", "race", "build", "bot", "pick", "gate"}


def _check_keys(table: dict[str, Any], allowed: set[str], where: str):
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; allowed: {sorted(allowed)}")


def _parse_stage(raw: dict[str, Any], index: int) -> Stage:
    name = str(raw.get("name", f"stage_{index + 1}"))
    where = f"stage {name!r}"
    _check_keys(raw, _STAGE_KEYS, where)
    for key in ("maps", "time_limit_minutes", "shaping_scale", "ent_coef", "opponents"):
        if key not in raw:
            raise ValueError(f"{where}: missing {key!r}")
    promote = raw.get("promote")
    if promote is not None:
        _check_keys(promote, _PROMOTE_KEYS, f"{where} promote")
        if "win_rate" not in promote:
            raise ValueError(f"{where}: promote needs a win_rate")
    window = int(promote.get("window", 20)) if promote else 20
    return Stage(
        name=name,
        opponents=tuple(_parse_opponent(o, where) for o in raw["opponents"]),
        maps=tuple(str(m) for m in raw["maps"]),
        time_limit_minutes=float(raw["time_limit_minutes"]),
        shaping_scale=float(raw["shaping_scale"]),
        ent_coef=float(raw["ent_coef"]),
        locked_actions=tuple(str(a) for a in raw.get("locked_actions", ())),
        gamma=float(raw["gamma"]) if "gamma" in raw else None,
        promote_win_rate=float(promote["win_rate"]) if promote else None,
        promote_window=window,
        promote_min_games=int(promote.get("min_games", window)) if promote else window,
    )


def _parse_opponent(raw: dict[str, Any], where: str) -> OpponentSpec:
    _check_keys(raw, _OPPONENT_KEYS, f"{where} opponent")
    kind = raw.get("kind")
    if kind not in OPPONENT_KINDS:
        raise ValueError(f"{where}: opponent kind must be one of {OPPONENT_KINDS}, not {kind!r}")
    weight = float(raw.get("weight", 1.0))
    if weight <= 0:
        raise ValueError(f"{where}: opponent weight must be positive")
    race = str(raw.get("race", "random")).lower()
    if race not in RACES:
        raise ValueError(f"{where}: race must be one of {RACES}, not {race!r}")
    build = str(raw.get("build", "random")).lower()
    if build not in AI_BUILDS:
        raise ValueError(f"{where}: build must be one of {AI_BUILDS}, not {build!r}")
    difficulty = raw.get("difficulty")
    if kind == "builtin" and difficulty not in DIFFICULTIES:
        raise ValueError(f"{where}: builtin difficulty must be one of {DIFFICULTIES}, not {difficulty!r}")
    pick = str(raw.get("pick", "pfsp"))
    if kind == "self" and pick not in SELF_PICKS:
        raise ValueError(f"{where}: self-play pick must be one of {SELF_PICKS}, not {pick!r}")
    # Self-play results hover near 50% by design, so they never gate promotion.
    gate = bool(raw.get("gate", True)) and kind != "self"
    return OpponentSpec(
        kind=kind,
        weight=weight,
        difficulty=difficulty,
        race=race,
        build=build,
        bot=str(raw.get("bot", "any")),
        pick=pick,
        gate=gate,
    )
