"""Play the RL model and the student it started from in matched games (same opponent, race,
build and map), and save the RL model's rollouts for measuring its gradients.

    python3 tools/rl_vs_start.py RL_CHECKPOINT OUTPUT_DIR

Uses the medium stage of train.toml. Results go to OUTPUT_DIR/games.jsonl; nothing is trained."""
import asyncio
import json
import pickle
import random
import sys
import tomllib
from pathlib import Path

import torch
from sc2.data import AIBuild, Difficulty, Race
from sc2.player import Bot, Computer

from hannibal.games import allow_concurrent_games, kill_all_games, play_game
from hannibal.rl5 import CommandAgent

PAIRS, PARALLEL, SAVE_ROLLOUTS, TIME_LIMIT = 50, 3, 24, 35 * 60


class Recorder(CommandAgent):
    """Plays as in training, but saves or drops its rollouts instead of learning from them."""
    save_to: Path | None = None

    def ppo_update(self, bootstrap):
        if self.save_to is not None:
            n = len(list(self.save_to.glob("rollout_*.pkl")))
            if n < SAVE_ROLLOUTS:
                b = self.rollout_buffer
                with open(self.save_to / f"rollout_{n:02d}.pkl", "wb") as f:
                    pickle.dump(dict(steps=b.steps, rewards=b.rewards, dones=b.dones, values=b.values,
                                     bootstrap=bootstrap), f)
        self.rollout_buffer.reset()
        return {}


async def main(checkpoint: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    config = tomllib.loads(Path("train.toml").read_text())
    stage = next(s for s in config["stages"] if s["name"] == "medium")
    maps = sorted(p.stem for p in Path("StarCraftII/maps").rglob("*.SC2Map") if p.parent.name.startswith("Ladder"))
    rng = random.Random(22)
    jobs = []
    for pair in range(PAIRS):
        game = dict(pair=pair, difficulty="Medium" if pair % 5 in (1, 3) else "MediumHard", map=rng.choice(maps),
                    race=rng.choice(["Terran", "Zerg", "Protoss"]),
                    build=rng.choice(["Rush", "Timing", "Power", "Macro", "Air"]))
        jobs += [dict(game, arm=arm) for arm in ("start", "rl")]
    log = out / "games.jsonl"       # a rerun plays only what is missing
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    done = {(r["pair"], r["arm"]) for r in rows if r["result"]}
    jobs = [j for j in jobs if (j["pair"], j["arm"]) not in done]
    print(len(done), "games done,", len(jobs), "to play", flush=True)
    queue = iter(jobs)

    def agent(arm):
        a = Recorder(init_from=config["model"]["init_from"], free_style_fraction=1.0, name=arm)
        if arm == "rl":
            a.load_checkpoint(checkpoint, load_optimizer=False, load_scheduler=False)
            a.save_to = out
        a.apply_curriculum(shaping_scale=stage["shaping_scale"], ent_coef=stage["ent_coef"], gamma=stage["gamma"])
        return a

    async def slot(i):
        await asyncio.sleep(5 * i)
        agents = {arm: agent(arm) for arm in ("start", "rl")}
        for job in queue:
            a = agents[job["arm"]]
            foe = Computer(Race[job["race"]], Difficulty[job["difficulty"]], AIBuild[job["build"]])
            try:
                result = await play_game(job["map"], [Bot(Race.Zerg, a), foe], TIME_LIMIT)
            except Exception as error:   # a crashed game is reported, not counted
                a.rollout_buffer.reset()
                result = None
                print("CRASH", job, repr(error), flush=True)
            row = dict(job, result=result.name if result else None, minutes=round(a.time / 60, 1))
            with open(out / "games.jsonl", "a") as f:
                print(json.dumps(row), file=f)
            print(row, flush=True)

    allow_concurrent_games()
    try:
        await asyncio.gather(*(slot(i) for i in range(PARALLEL)))
    finally:
        kill_all_games()


if __name__ == "__main__":
    torch.set_num_threads(2)
    asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2])))
