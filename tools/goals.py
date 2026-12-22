"""Teach the model to follow goals: whole plans, given to it as its style input.

    python3 -m tools.goals

Won games that show exactly one plan are labelled with it, whichever teacher played. Most
windows come from before the plan shows, when the goal is the only clue, and orders that
belong to another plan are penalised when that plan isn't the goal. The goals come after the teachers' styles, and style 0 still means no goal: on the model's own
play without a goal, the KL to the starting model is penalised. Settings: tools/goals.toml."""
import json
import random
import signal
import sys
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

from hannibal.command_net import CommandNet, LossWeights, NetConfig, imitation_loss, policy_eval
from hannibal.imitation import GameData, to_device
from hannibal.observation import GAME_TIME_NORM
from tools.late_game import ABILITY, ARRAYS, FLAT, Early, seconds

GOALS = ("flood", "roach", "macro")
WARREN, NEST = ABILITY["ZERGBUILD_ROACHWARREN"], ABILITY["ZERGBUILD_BANELINGNEST"]
LING, DRONE = ABILITY["LARVATRAIN_ZERGLING"], ABILITY["LARVATRAIN_DRONE"]
KEYS = ("ZERGBUILD_ROACHWARREN", "ZERGBUILD_BANELINGNEST", "ZERGBUILD_HATCHERY")
# Orders before EARLY that a goal rules out.
FORBIDDEN = {0: (WARREN, NEST), 1: (NEST,), 2: (WARREN,)}
EARLY = (75, 270)           # seconds: from the pool to where the plans have split


def goals_met(scalars, ability):
    """The one plan (index into GOALS) that a recorded game shows, in a list; or []."""
    minute = seconds(scalars) / 60

    def at(m, column, scale):
        return float(scalars[min(int(np.searchsorted(minute, m)), len(minute) - 1), column]) * scale

    def first(name):
        steps = np.nonzero((ability == ABILITY[name]).any(1))[0]
        return minute[steps[0]] if len(steps) else 99.0

    warren, den = first("ZERGBUILD_ROACHWARREN"), first("ZERGBUILD_HYDRALISKDEN")
    three = np.nonzero(scalars[:, 10] * 6 > 2.5)[0]
    three = minute[three[0]] if len(three) else 99.0
    if three <= 5.2:
        return [2] if den <= 7 and warren > 5 else []
    if warren <= 4:
        return [1]
    return [0] if warren > 5 and den > 7 and at(5, 9, 200) >= 28 and at(6, 5, 50) <= 26 else []


class Demos:
    def __init__(self, files, cfg, rng, size):
        self.cfg, self.rng, self.files = cfg, rng, files
        self.by_goal = {g: [f for f, met in files.items() if g in met] for g in range(len(GOALS))}
        self.games = [self.load(self.pick(i % len(GOALS))) for i in range(size)]
        self.next, self.thread, self.turn = None, None, 0

    def pick(self, goal):
        return self.rng.choice(self.by_goal[goal])

    def load(self, path):
        game = GameData(path, 0, 0.9995)
        end = int(np.searchsorted(seconds(game.scalars), self.cfg["minutes"] * 60))
        for name in ARRAYS:
            setattr(game, name, getattr(game, name)[:end].copy())
        game.goals = self.files[path]
        game.keys = [t for n in KEYS for t in np.nonzero((game.ability == ABILITY[n]).any(1))[0][:2].tolist()]
        return game

    def swap(self):
        if self.thread is not None:
            if self.thread.is_alive():
                return
            if self.next is not None:
                self.games[self.turn % len(self.games)] = self.next     # slot i keeps games of goal i % len(GOALS)
                self.turn += 1
            self.next = None
        path = self.pick(self.turn % len(self.games) % len(GOALS))

        def load():
            self.next = self.load(path)

        self.thread = threading.Thread(target=load, daemon=True)
        self.thread.start()

    def batch(self):
        c, parts, goals = self.cfg, [], []
        length = c["seq_len"] + c["burn_in"]
        for _ in range(c["batch_size"]):
            game = self.rng.choice(self.games)
            last = len(game) - length
            start = self.rng.randint(0, last)
            draw = self.rng.random()
            if draw < c["early_fraction"]:
                t = seconds(game.scalars)
                a, b = (max(0, int(np.searchsorted(t, x)) - c["burn_in"]) for x in EARLY)
                start = self.rng.randint(min(a, last), min(b, last))
            elif game.keys and draw < c["early_fraction"] + c["key_fraction"]:
                start = max(0, min(last, self.rng.choice(game.keys) - length + 1 + self.rng.randint(0, c["seq_len"] // 2)))
            part = game.slice(start, length)
            key = np.isin(part["ability"], [ABILITY[n] for n in KEYS])
            part["command_weight"] = np.where(key, c["key_weight"], 1.0).astype(np.float32)
            parts.append(part)
            goals.append(self.rng.choice(game.goals))
        return {k: np.stack([p[k] for p in parts]) for k in parts[0]}, np.array(goals)


def encode(net, b, burn, style):
    with torch.no_grad():
        _, state = net.encode(b["spatial"][:, :burn], b["scalars"][:, :burn], b["entities"][:, :burn], style)
    return net.encode(b["spatial"][:, burn:], b["scalars"][:, burn:], b["entities"][:, burn:], style, state)[0]


def main():
    cfg = tomllib.loads(Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_suffix(".toml")).read_text())
    stopping = []
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stopping.append(1))
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda")
    burn = cfg["burn_in"]
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(cfg["start"], map_location="cpu")
    base = ck["net_cfg"]["n_styles"]
    ref = CommandNet(NetConfig(**ck["net_cfg"])).to(device)
    ref.load_state_dict(ck["net"])
    ref.requires_grad_(False)
    net_cfg = dict(ck["net_cfg"], n_styles=base + len(GOALS), goal_core=True)
    weights = dict(ck["net"])
    old = weights["style_embed.weight"]
    # A goal starts out as no goal.
    weights["style_embed.weight"] = torch.cat([old, old[:1].repeat(len(GOALS), 1)])
    weights["goal_core.weight"] = torch.zeros(base + len(GOALS), net_cfg["d_core"])
    net = CommandNet(NetConfig(**net_cfg)).to(device)
    net.load_state_dict(weights)

    files, held = {}, {}
    for path in sorted(p for d in cfg["games"] for p in Path(d).rglob("*.npz") if ".tmp" not in p.name):
        with np.load(path) as d:
            won = json.loads(str(d["meta"]))["result"] == "Victory"
            met = goals_met(d["scalars"].astype(np.float32), d["ability"]) if won else []
        if met:
            (held if "heldout" in path.parts else files)[path] = met
    for goal in range(len(GOALS)):              # every goal is validated on at least three games
        spare = sorted(f for f, met in files.items() if goal in met)
        for path in spare[:max(0, 3 - sum(goal in met for met in held.values()))]:
            held[path] = files.pop(path)
    count = lambda x: {name: sum(i in m for m in x.values()) for i, name in enumerate(GOALS)}  # noqa: E731
    print("won games by goal:", count(files), "held out:", count(held), flush=True)
    early = Early(cfg["rollouts"], cfg, rng)
    demos = Demos(files, cfg, rng, cfg["pool_games"])
    checks = Demos.__new__(Demos)
    checks.cfg, checks.rng, checks.files = cfg, rng, held
    held_games = [checks.load(f) for f in sorted(held)]
    checks.games = held_games
    moments = [(g.goals[0], int(np.searchsorted(seconds(g.scalars), EARLY[0])), g) for g in held_games]
    late_checks = [checks.batch() for _ in range(16)]
    early_checks = [early.batch(held=True) for _ in range(8)]
    del checks

    def follow(arrays, goals):
        b = to_device(arrays, device)
        style = torch.from_numpy(goals).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            flat = {k: b[k][:, burn:].flatten(0, 1) for k in (*FLAT, "returns", "command_weight")}
            return imitation_loss(net, encode(net, b, burn, style), flat, LossWeights(value=0.0))

    def ruled_out(arrays, goals):
        """-log(1 - p) of the early orders that a wrong goal rules out, per window."""
        wrong = (goals + rng.randint(1, len(GOALS) - 1)) % len(GOALS)
        b = to_device({k: v for k, v in arrays.items() if k != "command_weight"}, device)
        style = torch.from_numpy(base + wrong).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc = encode(net, b, burn, style)
            p = net.ability_logits(enc, torch.tanh(net.context_init(enc.core)),
                                   b["available"][:, burn:].flatten(0, 1)).float().softmax(-1)
        p = p.view(len(goals), -1, p.shape[-1])
        bad = torch.stack([p[i, :, list(FORBIDDEN[int(w)])].sum(-1) for i, w in enumerate(wrong)])
        early = b["scalars"][:, burn:, 4] * GAME_TIME_NORM < EARLY[1]
        return (-torch.log1p(-bad.clamp(max=0.999)) * early).sum(1).mean()

    def moments_check():
        """The same early moments under each goal: do the orders change?"""
        table = {}
        for goal, start, game in moments:
            stop = int(np.searchsorted(seconds(game.scalars), EARLY[1]))
            keys = [t for a in (WARREN, NEST) for t in np.nonzero((game.ability == a).any(1))[0][:1] if t < stop]
            for given in range(len(GOALS)):
                style, state, pieces = torch.tensor([base + given], device=device), None, []
                for at in range(start - burn, stop, 96):        # in pieces, for the GPU's memory
                    b = to_device({k: v[None] for k, v in game.slice(at, min(96, stop - at)).items()}, device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        enc, state = net.encode(b["spatial"], b["scalars"], b["entities"], style, state)
                        pieces.append(net.ability_logits(enc, torch.tanh(net.context_init(enc.core)),
                                                         b["available"][0]).float().softmax(-1))
                p = torch.cat(pieces)[burn:]
                ling, drone = p[:, LING].sum().item(), p[:, DRONE].sum().item()
                table.setdefault(("ling share", GOALS[given]), []).append(ling / (ling + drone))
                for t in keys:
                    a = WARREN if (game.ability[t] == WARREN).any() else NEST
                    q = p[t - start]
                    name = "warren" if a == WARREN else "nest"
                    table.setdefault((name, GOALS[given]), []).append((q[a] / (1 - q[0]).clamp(min=1e-6)).item())
        for what in ("warren", "nest", "ling share"):
            print(f"    {what:10s} given", " ".join(f"{g} {np.mean(table[what, g]):.3f}" for g in GOALS if (what, g) in table),
                  f"(n {len(table.get((what, GOALS[0]), []))})", flush=True)

    def drift(arrays):
        b = to_device(arrays, device)
        style = torch.zeros(len(b["scalars"]), dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            flat = {k: b[k][:, burn:].flatten(0, 1) for k in FLAT}
            with torch.no_grad():
                ref_enc = encode(ref, b, burn, style)
            return policy_eval(net, encode(net, b, burn, style), flat, ref, ref_enc).kl.mean()

    def validate(update):
        with torch.no_grad():
            right, wrong, none = [], [], []
            for a, g in late_checks:
                for rows, s in ((right, base + g), (wrong, base + (g + 1 + rng.randrange(len(GOALS) - 1)) % len(GOALS)), (none, g * 0)):
                    st = follow(a, s)[1]
                    rows.append(st["ability"] + st["selection"])
            moments_check()
            m = dict(update=update, right_goal=np.mean(right), other_goal=np.mean(wrong), no_goal=np.mean(none),
                     drift=np.mean([drift(a).item() for a in early_checks]))
        m = {k: float(v) for k, v in m.items()}
        print(time.strftime("%T"), "VALIDATION", " ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        with open(out / "log.jsonl", "a") as f:
            print(json.dumps(m), file=f)

    def save(update):
        torch.save(dict({k: v for k, v in ck.items() if k not in ("optimizer", "scheduler")}, net=net.state_dict(),
                        net_cfg=net_cfg, goals=GOALS, goal_update=update), out / "tmp.pt")
        (out / "tmp.pt").replace(out / "latest.pt")

    emb, core = net.style_embed.weight, net.goal_core.weight
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if p is not emb and p is not core]},
                             {"params": [emb, core], "lr": cfg["goal_lr"], "weight_decay": 0.0}], lr=cfg["lr"], weight_decay=1e-4)
    validate(0)
    recent, started = [], time.time()
    for update in range(1, cfg["updates"] + 1):
        opt.zero_grad(set_to_none=True)
        arrays, goals = demos.batch()
        loss, stats = follow(arrays, base + goals)
        loss.backward()
        other = ruled_out(arrays, goals)
        (cfg["contrast"] * other).backward()
        kl = drift(early.batch())
        (cfg["hold"] * kl).backward()
        emb.grad[1:base] = 0
        core.grad[:base] = 0        # no goal: no vector
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        recent.append((stats["ability"] + stats["selection"], kl.item(), other.item()))
        if update % cfg["swap_every"] == 0:
            demos.swap()
        if update % 50 == 0:
            a, b, c = np.mean(recent, 0)
            recent = []
            print(f"update {update}: loss {a:.3f}, drift without a goal {b:.4f}, ruled-out orders {c:.4f}, "
                  f"{(time.time() - started) / update:.2f} s an update", flush=True)
        if update % cfg["validate_every"] == 0 or update == cfg["updates"] or stopping:
            validate(update)
            save(update)
        if stopping:
            break


if __name__ == "__main__":
    main()
