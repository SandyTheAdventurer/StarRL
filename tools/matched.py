"""Play models in matched games: the same opponents, races, builds and maps for each.

    python3 -m tools.matched [CONFIG]

Settings are in tools/matched.toml. Nothing is trained. The arms are the models `old` and `new`
(arms = ["new"] plays one of them only). With [handover] (teacher = minute) they are teachers
that play until that minute and then hand over to the model `new`. With `goals` (names from
the checkpoint `new`, and "none") they are that model playing for each goal.

Each game writes a row to `out`: the result; at full minutes the drones, bases, army supply,
supply, minerals, gas, larvae and drones on gas; when each kind of building or upgrade was
first there (seconds); and the model's orders. A rerun plays what is missing."""
import json
import random
import sys
import threading
import time
import tomllib
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any

from hannibal.memory import PUSH_AFTER_SECONDS, PUSH_MB, push_unused
from hannibal.processes import GameProcesses


def arms(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What each arm adds to a game's job (hannibal/game_process.py, play)."""
    if cfg.get("handover"):
        return {teacher: {"net": cfg["new"], "handover": (teacher, minute)} for teacher, minute in cfg["handover"].items()}
    if cfg.get("goals"):
        import torch
        ck = torch.load(cfg["new"], map_location="cpu")
        first = ck["net_cfg"]["n_styles"] - len(ck["goals"])
        return {goal: {"net": cfg["new"], "style": 0 if goal == "none" else first + ck["goals"].index(goal)}
                for goal in cfg["goals"]}
    return {arm: {"net": cfg[arm]} for arm in cfg.get("arms", ("old", "new"))}


def jobs(cfg: dict[str, Any], done: set[tuple[int, str]]) -> list[dict[str, Any]]:
    maps = sorted(p.stem for p in Path("StarCraftII/maps").rglob("*.SC2Map") if p.parent.name.startswith("Ladder"))
    rng = random.Random(cfg["seed"])
    out = []
    for pair in range(cfg["pairs"]):
        game = dict(pair=pair, difficulty=cfg["difficulties"][pair % len(cfg["difficulties"])], map=rng.choice(maps),
                    race=rng.choice(["Terran", "Zerg", "Protoss"]),
                    build=rng.choice(["Rush", "Timing", "Power", "Macro", "Air"]))
        out += [dict(game, arm=arm) for arm in arms(cfg) if (pair, arm) not in done]
    return out


def main() -> None:
    cfg = tomllib.loads(Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_suffix(".toml")).read_text())
    out = Path(cfg["out"])
    rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    todo = jobs(cfg, {(r["pair"], r["arm"]) for r in rows if r["result"]})
    extra = arms(cfg)
    print(len(todo), "games to play", flush=True)
    processes = GameProcesses(min(cfg["processes"], max(1, len(todo))))
    idle, playing = list(processes.lines), {}
    try:
        while todo or playing:
            if todo and idle:
                line, job = idle.pop(0), todo.pop(0)
                line.send(("game", dict(job, **extra[job["arm"]], kind="match", seed=random.randrange(2**31),
                                        time_limit=cfg["time_limit_minutes"] * 60)))
                playing[line] = job
                threading.Timer(PUSH_AFTER_SECONDS, push_unused, (PUSH_MB,)).start()
                if idle:
                    time.sleep(2)               # not all of StarCraft's starts at once
                    continue
            for line in wait(list(playing), timeout=60):
                _, result, report = line.recv()
                row = dict(playing.pop(line), result=result, **report)
                with open(out, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print({k: v for k, v in row.items() if k not in ("minutes", "first", "orders")}, flush=True)
                idle.append(line)
    finally:
        processes.close()


if __name__ == "__main__":
    main()
