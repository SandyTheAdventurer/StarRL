"""Imitation pretraining for arch5, configured by pretrain.toml.

Stages, run one after another in the order `tasks` lists them:
  record   games of the scripted teachers (hannibal/teachers) against the built-in AI,
           into the demo ring (hannibal/demos.py)
  imitate  behaviour cloning on the ring (hannibal/imitation.py)
  dagger   play student games, label with teachers and refit on mixed data
  evaluate the imitation network (hannibal/student.py) against the built-in AI
  rl       PPO from the imitation weights: train.py with train.toml (hannibal/rl5.py)
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import shutil
import random
import time
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from loguru import logger
from sc2.data import AIBuild, Difficulty, Race, Result
from sc2.player import Bot, Computer, Human

from hannibal.demos import DemoRecorder
from hannibal.games import allow_concurrent_games, kill_all_games, play_game
from hannibal.imitation import ImitationConfig, train
from hannibal.teachers import TEACHERS

CONFIG_PATH = Path(__file__).with_name("pretrain.toml")
MAPS_DIR = Path("StarCraftII/maps")
RACES = {"random": Race.Random, "terran": Race.Terran, "zerg": Race.Zerg, "protoss": Race.Protoss}
BUILDS = {"random": AIBuild.RandomBuild, "rush": AIBuild.Rush, "timing": AIBuild.Timing,
          "power": AIBuild.Power, "macro": AIBuild.Macro, "air": AIBuild.Air}


@dataclass(frozen=True)
class Opponent:
    difficulty: Difficulty
    race: Race
    build: AIBuild
    weight: float

    @property
    def label(self) -> str:
        return f"{self.difficulty.name} {self.race.name}"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(path, "rb") as f:
        config = tomllib.load(f)
    record = config.get("record", {})
    unknown = sorted(set(record.get("teachers", [])) - set(TEACHERS))
    if unknown:
        raise ValueError(f"{path.name}: unknown teachers {unknown}; known: {sorted(TEACHERS)}")
    if not record.get("teachers"):
        raise ValueError(f"{path.name}: [record] teachers is empty")
    return config


def parse_opponents(raw: list[dict[str, Any]]) -> list[Opponent]:
    if not raw:
        raise ValueError("[record] needs at least one opponent")
    opponents = []
    for entry in raw:
        try:
            opponents.append(Opponent(
                Difficulty[entry["difficulty"]],
                RACES[entry.get("race", "random")],
                BUILDS[entry.get("build", "random")],
                float(entry.get("weight", 1.0)),
            ))
        except KeyError as error:
            raise ValueError(f"[[record.opponents]]: bad value {error} in {entry}") from None
    return opponents


def resolve_maps(names: list[str]) -> list[str]:
    installed = {p.stem: p for p in MAPS_DIR.rglob("*.SC2Map") if "mini_games" not in p.parts}
    result: set[str] = set()
    for name in names:
        if name == "ladder":
            result.update(n for n, p in installed.items() if p.parent.name.startswith("Ladder"))
        elif name in installed:
            result.add(name)
        else:
            raise ValueError(f"map {name!r} is not in {MAPS_DIR}")
    if not result:
        raise ValueError(f"no maps found in {MAPS_DIR}")
    return sorted(result)


async def record(config: dict[str, Any], *, actor_checkpoint: Path | None = None) -> None:
    net = None
    if actor_checkpoint:
        import torch
        from hannibal.student import Student, load_net

        net, styles = load_net(actor_checkpoint, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    rec = config["record"]
    data = config.get("data", {})
    opponents = parse_opponents(rec.get("opponents", []))
    maps = resolve_maps(rec.get("maps", ["ladder"]))
    rng = random.Random(int(rec.get("seed", 0)))
    teachers = list(rec["teachers"])
    weights = rec.get("teacher_weights", {})
    teacher_weights = [float(weights.get(t, 1.0)) for t in teachers]
    total = int(rec.get("games", 1))
    time_limit = int(float(rec.get("time_limit_minutes", 45)) * 60)
    root = Path(data.get("dir", "data/demos"))
    ring_bytes = int(float(data.get("ring_gb", 6.0)) * 1024**3)
    held_out = int(data.get("held_out_per_teacher", 10))

    queue: asyncio.Queue[int] = asyncio.Queue()
    for index in range(total):
        queue.put_nowait(index)
    results: list[tuple[str, str, str, str]] = []

    async def slot(slot_index: int) -> None:
        await asyncio.sleep(5 * slot_index)   # stagger the SC2 launches
        while not queue.empty():
            index = queue.get_nowait()
            name = (teachers[index % len(teachers)] if net is not None else
                    rng.choices(teachers, weights=teacher_weights)[0])
            opponent = rng.choices(opponents, weights=[o.weight for o in opponents])[0]
            map_name = rng.choice(maps)
            recorder = DemoRecorder(root, name, ring_bytes=ring_bytes, held_out=held_out,
                                    extra_meta={"opponent": opponent.label})
            teacher = TEACHERS[name](recorder=recorder, seed=rng.randrange(2**31),
                                     strict=bool(rec.get("strict", True)))
            if net is not None:
                # One expert observes from frame zero. Only the student issues orders.
                # Alternate between matching style and unconditioned play.
                # actor_unconditioned plays every game as style 0.
                style = (0 if rec.get("actor_unconditioned") or (index // len(teachers)) % 2
                         else styles.index(name) + 1)
                teacher.student = Student(net, style=style, seed=rng.randrange(2**31))
                recorder.extra_meta.update(actor=str(actor_checkpoint), actor_style=style)
            players: list[Bot | Computer | Human] = [Bot(Race.Zerg, teacher, name=name),
                       Computer(opponent.race, opponent.difficulty, opponent.build)]
            logger.info(f"Game {index + 1}/{total}: {name} vs {opponent.label} on {map_name}")
            try:
                result = await play_game(map_name, players, time_limit)
            except Exception:
                logger.exception(f"Game {index + 1} failed; nothing recorded")
                results.append((name, opponent.label, map_name, "crashed"))
                continue
            label = result.name if isinstance(result, Result) else str(result)
            results.append((name, opponent.label, map_name, label))
            logger.info(f"Game {index + 1}: {label} ({dict(teacher.stats)})")

    allow_concurrent_games()
    try:
        await asyncio.gather(*(slot(i) for i in range(max(1, int(rec.get("parallel_games", 1))))))
    finally:
        kill_all_games()
    for name, opponent, map_name, label in results:
        logger.info(f"{name:>12} vs {opponent:<18} {map_name:<28} {label}")

    if net is not None and any(label == "crashed" for _, _, _, label in results):
        raise RuntimeError("A DAgger game crashed. Check the log before fitting corrections.")


def dagger(config: dict[str, Any]) -> None:
    """Collect student trajectories and fine-tune on original and accumulated expert labels."""
    settings = config["dagger"]
    base = imitation_config(config)
    out = Path(base.out_dir)
    root = Path(settings["dir"])
    if root.resolve() == Path(base.data_dir).resolve():
        raise ValueError("Corrections must be stored separately from the source demonstrations")
    actor = out / "imitation_best.pt"
    for iteration in range(1, settings["rounds"] + 1):
        folder = out / f"dagger{iteration}"
        trajectories = root / str(iteration)
        if not (trajectories / "complete.json").exists():
            rec = dict(config["record"], games=settings["games"], strict=True,
                       seed=config["record"].get("seed", 0) + iteration,
                       parallel_games=settings["parallel_games"],
                       time_limit_minutes=settings["time_limit_minutes"])
            data = dict(config["data"], dir=str(trajectories), held_out_per_teacher=0)
            asyncio.run(record(dict(config, record=rec, data=data), actor_checkpoint=actor))
            (trajectories / "complete.json").write_text(json.dumps({"actor": str(actor)}))
        cfg = replace(base, out_dir=str(folder), init_from=str(actor), correction_dir=str(root),
                      lr=settings["lr"], updates=settings["updates"], validate_every=500, checkpoint_every=500)
        actor = train(cfg, log_path=folder / "imitation_log.jsonl")


def passes_gate(results, minimum_wins):
    wins = {level: sum(label == "Victory" and opponent.split()[0] == level
                       for _, opponent, _, label, _ in results) for level in minimum_wins}
    logger.info(f"Evaluation wins {wins}, required {minimum_wins}")
    return all(wins[level] >= target for level, target in minimum_wins.items())


async def evaluate(config: dict[str, Any]) -> bool:
    import torch

    from hannibal.student import Student, load_net

    ev = config.get("evaluate", {})
    rec = config["record"]
    opponents = parse_opponents(ev.get("opponents", []))
    maps = resolve_maps(ev.get("maps", rec.get("maps", ["ladder"])))
    rng = random.Random(int(ev.get("seed", 0)))
    total = int(ev.get("games", 10))
    time_limit = int(float(ev.get("time_limit_minutes", 45)) * 60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, teachers = load_net(ev.get("checkpoint", "checkpoints/arch5/imitation_best.pt"), device)
    styles = ev.get("styles", ["none"])
    for style in styles:
        if style != "none" and style not in teachers:
            raise ValueError(f"[evaluate] styles: {style!r} is not one of the checkpoint's teachers {teachers}")

    queue: asyncio.Queue[int] = asyncio.Queue()
    for index in range(total):
        queue.put_nowait(index)
    results: list[tuple[str, str, str, str, float]] = []

    async def slot(slot_index: int) -> None:
        await asyncio.sleep(5 * slot_index)
        while not queue.empty():
            index = queue.get_nowait()
            style = styles[index % len(styles)]
            opponent = opponents[(index // len(styles)) % len(opponents)]
            map_name = rng.choice(maps)
            student = Student(net, style=0 if style == "none" else teachers.index(style) + 1,
                              greedy=bool(ev.get("greedy", False)), seed=rng.randrange(2**31))
            players: list[Bot | Computer | Human] = [Bot(Race.Zerg, student, name="student"),
                                                     Computer(opponent.race, opponent.difficulty, opponent.build)]
            logger.info(f"Eval {index + 1}/{total}: student ({style}) vs {opponent.label} on {map_name}")
            try:
                result = await play_game(map_name, players, time_limit)
            except Exception:
                logger.exception(f"Eval {index + 1} failed")
                results.append((style, opponent.label, map_name, "crashed", 0.0))
                continue
            label = result.name if isinstance(result, Result) else str(result)
            results.append((style, opponent.label, map_name, label, student.time / 60))
            logger.info(f"Eval {index + 1}: {label} ({dict(student.stats)})")

    allow_concurrent_games()
    try:
        await asyncio.gather(*(slot(i) for i in range(max(1, int(ev.get("parallel_games", 1))))))
    finally:
        kill_all_games()
    for style, opponent, map_name, label, minutes in results:
        logger.info(f"EVAL {style:>12} vs {opponent:<18} {map_name:<28} {label:<8} {minutes:5.1f} min")

    if any(label == "crashed" for _, _, _, label, _ in results):
        raise RuntimeError("Evaluation incomplete due to a game crash")
    return passes_gate(results, ev.get("minimum_wins", {}))


def validate_candidates(config: dict[str, Any]) -> None:
    import torch

    ev = config["evaluate"]
    candidates = [Path(ev["checkpoint"])]
    if "dagger" in config["tasks"]:
        candidates += [candidates[0].parent / f"dagger{i}" / "imitation_best.pt"
                       for i in range(1, config["dagger"]["rounds"] + 1)]
    # The same fixed held-out sequences are used at every iteration. Evaluate
    # strongest first and try the next checkpoint if the live gate fails.
    if len(candidates) > 1:
        candidates.sort(key=lambda p: torch.load(p, map_location="cpu")["val"]["score"])
    for path in candidates:
        logger.info(f"Evaluating {path}")
        if asyncio.run(evaluate(dict(config, evaluate=dict(ev, checkpoint=str(path))))):
            if "rl" in config["tasks"] and ev.get("minimum_wins"):
                selected = Path(config["imitation"]["out_dir"]) / "selected.pt"
                shutil.copyfile(path, selected)
                logger.info(f"Selected {path} for RL")
            return
    raise RuntimeError("No candidate passed the live evaluation targets. PPO has not started.")


def imitation_config(config: dict[str, Any]) -> ImitationConfig:
    section = dict(config.get("imitation", {}))
    known = set(ImitationConfig.__dataclass_fields__)
    unknown = sorted(set(section) - known)
    if unknown:
        raise ValueError(f"[imitation]: unknown settings {unknown}; known: {sorted(known)}")
    return ImitationConfig(data_dir=config.get("data", {}).get("dir", "data/demos"),
                           teachers=list(config["record"]["teachers"]), **section)


def imitate(config: dict[str, Any]) -> None:
    cfg = imitation_config(config)
    Path("logs").mkdir(exist_ok=True)
    best = train(cfg, log_path=Path(cfg.out_dir) / "imitation_log.jsonl")
    logger.info(f"imitation finished; best weights in {best}")


STAGES = ("record", "imitate", "dagger", "evaluate", "rl")


def run_stage(stage: str, config: dict[str, Any]) -> None:
    """One stage of the chain, in its own process (see main)."""
    if stage == "record":
        asyncio.run(record(config))
    elif stage == "imitate":
        imitate(config)
    elif stage == "dagger":
        dagger(config)
    elif stage == "evaluate":
        validate_candidates(config)
    elif stage == "rl":
        # Imported when the chain gets here, so code written while earlier stages ran
        # is the code that runs.
        # It is train.py with train.toml ([model] arch = 5), as if run on its own.
        import train
        train.main()


def main() -> None:
    """Run the stages in `tasks` one after another. Each runs in a fresh process so the
    next starts with clean memory (the GPU and the game pool), and the chain stops at
    the first stage that fails."""
    config = load_config()
    tasks = list(config.get("tasks", ["record"]))
    unknown = [t for t in tasks if t not in STAGES]
    if unknown or not tasks:
        raise ValueError(f"{CONFIG_PATH.name}: tasks must be stages from {list(STAGES)}, in order; not {tasks}")
    if "imitate" in tasks:
        imitation_config(config)            # fail now, not hours later, on a bad setting
    context = multiprocessing.get_context("spawn")
    for stage in tasks:
        logger.info(f"=== stage {stage} ===")
        started = time.time()
        process = context.Process(target=run_stage, args=(stage, config), name=stage)
        process.start()
        process.join()
        minutes = (time.time() - started) / 60
        if process.exitcode != 0:
            logger.error(f"stage {stage} failed (exit code {process.exitcode}) after {minutes:.0f} min; stopping")
            raise SystemExit(1)
        logger.info(f"=== stage {stage} done in {minutes:.0f} min ===")


if __name__ == "__main__":
    main()
