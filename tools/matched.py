"""Play two models in matched games, each game in a process of its own.

    python3 -m tools.matched

Settings are in tools/matched.toml. Nothing is trained. Besides the result, a row holds the
model's drones, bases, army supply, supply, minerals, gas, larvae and drones on gas at full
minutes, when each kind of building or upgrade was first seen (seconds), and all its orders.
A rerun plays what is missing. arms = ["new"] plays one model only. With `goals` (a list of
names from the checkpoint `new`, and "none"), the arms are that model playing for each goal.
With [handover] (teacher = minute), the arms are teachers that play until that minute and
then hand over to the model `new`; `orders` then counts the model's part only."""
import asyncio
import json
import multiprocessing as mp
import random
import signal
import sys
import tomllib
from pathlib import Path


def play(jobs, cfg):
    import torch
    from sc2.data import AIBuild, Difficulty, Race
    from sc2.player import Bot, Computer

    from hannibal.games import allow_concurrent_games, kill_all_games, play_game
    from hannibal.rl5 import CommandAgent
    from sc2.ids.unit_typeid import UnitTypeId

    signal.signal(signal.SIGTERM, lambda *_: (kill_all_games(), sys.exit(1)))
    torch.set_num_threads(1)
    goals = cfg.get("goals")
    init_from = cfg["new"] if goals else tomllib.loads(Path("train.toml").read_text())["model"]["init_from"]

    class Log:
        """Notes the state of the game at full minutes."""

        async def on_start(self):
            self.minutes, self.first = {}, {}
            await super().on_start()

        async def on_step(self, iteration):
            minute = int(self.time // 60)
            if minute and str(minute) not in self.minutes:
                self.minutes[str(minute)] = [self.units(UnitTypeId.DRONE).amount, self.townhalls.amount,
                                             int(self.supply_army), int(self.supply_used), int(self.minerals),
                                             int(self.vespene), self.larva.amount,
                                             sum(g.assigned_harvesters for g in self.gas_buildings.ready)]
            for thing in (*(u.name for u in self.structures), *(u.name for u in self.state.upgrades)):
                self.first.setdefault(thing, int(self.time))
            await super().on_step(iteration)

    class Player(Log, CommandAgent):
        pass

    def handover(name, minute):
        """A bot: the teacher's play until `minute`, then the model's."""
        import numpy as np

        from hannibal.rl5 import _ABILITY_NAMES
        from hannibal.student import Student, load_net
        from hannibal.teachers import TEACHERS

        net, _ = load_net(cfg["new"], torch.device("cuda"))

        class Model(Student):
            async def act(self, bot, observation, context):
                decode = context.decode

                def counted(code):
                    bot._orders[_ABILITY_NAMES[code.ability]] = bot._orders.get(_ABILITY_NAMES[code.ability], 0) + 1
                    return decode(code)

                context.decode = counted
                await super().act(bot, observation, context)

        class Watch:
            """In a recorder's place: shows the model the teacher's opening, for its memory."""

            def __init__(self, model):
                self.model = model

            def start(self, **_):
                self.model._state = None

            def add(self, observation, context, encoded, reward):
                if bot.student is None:
                    f = lambda a: torch.from_numpy(np.asarray(a)).cuda().float()[None, None]  # noqa: E731
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        _, self.model._state = net.encode(f(observation.spatial), f(observation.scalars),
                                                          f(observation.entities), self.model.style, self.model._state)

            def finish(self, *_, **__):
                return None

        class Handover(Log, TEACHERS[name]):
            async def on_start(self):
                self._orders, self.student = {}, None
                await super().on_start()

            async def on_step(self, iteration):
                if self.student is None and self.time >= minute * 60:
                    self.student = model
                await super().on_step(iteration)

            async def decide_style(self, plan):
                if self.student is None:
                    await super().decide_style(plan)

        model = Model(net, seed=cfg["seed"])
        bot = Handover(recorder=Watch(model), seed=cfg["seed"], strict=False)
        return bot

    allow_concurrent_games()
    agents = {name: handover(name, minute) for name, minute in cfg.get("handover", {}).items()}
    known = torch.load(cfg["new"], map_location="cpu").get("goals", ()) if goals else ()
    for arm in goals or ([] if agents else cfg.get("arms", ("old", "new"))):
        # Sampled, as in training; full precision is faster one step at a time.
        a = Player(train_mode=False, init_from=init_from, precision="fp32", name=arm,
                   free_style_fraction=1.0)
        a.load_checkpoint(cfg["new" if goals else arm], load_optimizer=False, load_scheduler=False)
        if goals and arm != "none":
            style = a.net_cfg.n_styles - len(known) + known.index(arm)
            a.pick_style = lambda style=style: style
        agents[arm] = a
    while (job := jobs.get()) is not None:
        a = agents[job["arm"]]
        foe = Computer(Race[job["race"]], Difficulty[job["difficulty"]], AIBuild[job["build"]])
        try:
            result = asyncio.run(play_game(job["map"], [Bot(Race.Zerg, a), foe], cfg["time_limit_minutes"] * 60))
        except Exception as error:      # reported, not counted
            result = None
            print("CRASH", job, repr(error), flush=True)
        row = dict(job, result=result.name if result else None, length=round(a.time / 60, 1),
                   minutes=getattr(a, "minutes", {}), first=getattr(a, "first", {}),
                   orders=dict(getattr(a, "_orders", {})))
        with open(cfg["out"], "a") as f:
            f.write(json.dumps(row) + "\n")
        print({k: v for k, v in row.items() if k not in ("minutes", "first", "orders")}, flush=True)
    kill_all_games()


def main():
    cfg = tomllib.loads(Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_suffix(".toml")).read_text())
    maps = sorted(p.stem for p in Path("StarCraftII/maps").rglob("*.SC2Map") if p.parent.name.startswith("Ladder"))
    rng = random.Random(cfg["seed"])
    out = Path(cfg["out"])
    rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    done = {(r["pair"], r["arm"]) for r in rows if r["result"]}
    context = mp.get_context("spawn")
    jobs = context.Queue()
    for pair in range(cfg["pairs"]):
        game = dict(pair=pair, difficulty=cfg["difficulties"][pair % len(cfg["difficulties"])], map=rng.choice(maps),
                    race=rng.choice(["Terran", "Zerg", "Protoss"]),
                    build=rng.choice(["Rush", "Timing", "Power", "Macro", "Air"]))
        for arm in list(cfg.get("handover", ())) or cfg.get("goals") or cfg.get("arms", ("old", "new")):
            if (pair, arm) not in done:
                jobs.put(dict(game, arm=arm))
    workers = [context.Process(target=play, args=(jobs, cfg)) for _ in range(cfg["processes"])]
    for w in workers:
        jobs.put(None)
        w.start()
    for w in workers:
        w.join()


if __name__ == "__main__":
    main()
