"""Teach the RL model its teachers' late game, and hold its early game where RL left it.

    python3 -m tools.late_game

Settings are in tools/late_game.toml. Each update takes imitation windows from after the
teacher's switch to a bigger economy, some of them leading up to a key building (tech), so
the model also learns to save for it, plus windows of the model's own play from before it,
on which the KL to the starting model is penalised. The result is an RL checkpoint
without an optimizer: train.py and tools/rl_vs_start.py can load it."""
import json
import os
import random
import signal
import sys
import threading
import time
import tomllib
from glob import glob
from pathlib import Path

import numpy as np
import torch

from hannibal.actions import N_ABILITIES
from hannibal.command_net import CommandNet, LossWeights, NetConfig, imitation_loss, policy_eval
from hannibal.imitation import GameData, to_device
from hannibal.playing import ABILITY_NAMES
from hannibal.observation import GAME_TIME_NORM, N_OWN_TOKENS

ARRAYS = ("spatial", "scalars", "entities", "available", "ability", "units", "target_kind", "target_token",
          "cell", "sub", "queued", "returns")
FLAT = ("available", "ability", "units", "target_kind", "target_token", "cell", "sub", "queued")


ABILITY = {name: i for i, name in enumerate(ABILITY_NAMES)}


def crop(game: GameData, start: int) -> GameData:
    for name in ARRAYS:
        setattr(game, name, getattr(game, name)[start:].copy())
    return game


def seconds(scalars: np.ndarray) -> np.ndarray:
    return scalars[:, 4].astype(np.float32) * GAME_TIME_NORM


class Late:
    """Late parts of recorded games, a few in RAM at a time."""

    def __init__(self, files, cfg, rng, size):
        self.files, self.cfg, self.rng = files, cfg, rng
        self.games = [self.load(f) for f in rng.sample(files, min(size, len(files)))]
        self.next, self.thread = None, None

    def load(self, path):
        game = GameData(path, 0, 0.9995)
        c, t = self.cfg, seconds(game.scalars)
        length = c["seq_len"] + c["burn_in"]
        first = max(0, int(np.searchsorted(t, c["switch_seconds"])) - c["burn_in"])
        # The first order of each tech building; the Lair often comes before the switch.
        events = {}
        for name in c["tech"]:
            at = np.nonzero((game.ability == ABILITY[name]).any(1) & (t > c["tech_from_seconds"]))[0]
            if len(at) and at[0] >= length:
                events[name] = int(at[0])
        start = min([first, *(e - length for e in events.values())])
        game = crop(game, start)
        game.first, game.events = first - start, {k: e - start for k, e in events.items()}
        return game

    def swap(self):
        """Put in the game loaded in the background, if it's ready, and load another."""
        if self.thread is not None:
            if self.thread.is_alive():
                return
            if self.next is not None:
                self.games[self.rng.randrange(len(self.games))] = self.next
            self.next = None
        loaded = {g.path for g in self.games}
        rest = [f for f in self.files if f not in loaded]
        if rest:
            path = self.rng.choice(rest)

            def load():
                self.next = self.load(path)

            self.thread = threading.Thread(target=load, daemon=True)
            self.thread.start()

    def window(self, game, start):
        """A window, with the tech orders weighted up: there is one of each a game."""
        c = self.cfg
        part = game.slice(start, c["seq_len"] + c["burn_in"])
        tech = np.isin(part["ability"], [ABILITY[n] for n in c["tech"]])
        part["command_weight"] = np.where(tech, c["tech_weight"], 1.0).astype(np.float32)
        return part

    def batch(self, tech_only=False):
        c, parts = self.cfg, []
        length = c["seq_len"] + c["burn_in"]
        with_tech = [g for g in self.games if g.events]
        for _ in range(c["batch_size"]):
            if with_tech and (tech_only or self.rng.random() < c["tech_fraction"]):
                game = self.rng.choice(with_tech)
                at = self.rng.choice(list(game.events.values()))
                # The order falls in the second half of the steps that get a gradient.
                start = at - length + 1 + self.rng.randint(0, c["seq_len"] // 2)
                parts.append(self.window(game, max(0, min(start, len(game) - length))))
                continue
            game = self.rng.choice(self.games)
            last = len(game) - length
            if self.rng.random() < c["transition_fraction"]:
                last = min(last, game.first + 672)
            parts.append(self.window(game, self.rng.randint(game.first, last)))
        return {k: np.stack([p[k] for p in parts]) for k in parts[0]}


class Early:
    """The RL model's own play before the switch."""

    def __init__(self, pattern, cfg, rng):
        import pickle
        self.cfg, self.rng, self.pieces = cfg, rng, []
        length = cfg["seq_len"] + cfg["burn_in"]
        for path in sorted(glob(os.path.expanduser(pattern))):
            with open(path, "rb") as f:
                steps = pickle.load(f)["steps"]
            t = seconds(np.stack([s["scalars"] for s in steps]))
            cuts = [0, *(np.nonzero(np.diff(t) < 0)[0] + 1).tolist(), len(t)]
            for a, b in zip(cuts, cuts[1:]):
                b = a + int(np.searchsorted(t[a:b], cfg["switch_seconds"]))
                if b - a >= length:
                    self.pieces.append({k: np.stack([s[k] for s in steps[a:b]]) for k in ARRAYS if k in steps[0]})
        if len(self.pieces) < 2:
            raise RuntimeError("Too little early play recorded")
        self.held = self.pieces[::6]            # validation pieces, never trained on
        self.pieces = [p for i, p in enumerate(self.pieces) if i % 6]

    def batch(self, held=False):
        c, parts = self.cfg, []
        length = c["seq_len"] + c["burn_in"]
        pieces = self.held if held else self.pieces
        for piece in self.rng.choices(pieces, weights=[len(p["cell"]) for p in pieces], k=c["batch_size"]):
            a = self.rng.randint(0, len(piece["cell"]) - length)
            part = {k: v[a:a + length] for k, v in piece.items()}
            part["available"] = np.unpackbits(part["available"], axis=-1, count=N_ABILITIES).astype(bool)
            part["units"] = np.unpackbits(part["units"], axis=-1, count=N_OWN_TOKENS).astype(bool)
            for k in ("ability", "target_kind", "target_token", "cell", "sub"):
                part[k] = part[k].astype(np.int64)
            parts.append(part)
        return {k: np.stack([p[k] for p in parts]) for k in parts[0]}


def encode(net, b, burn):
    style = torch.zeros(len(b["scalars"]), dtype=torch.long, device=b["scalars"].device)
    with torch.no_grad():
        _, state = net.encode(b["spatial"][:, :burn], b["scalars"][:, :burn], b["entities"][:, :burn], style)
    return net.encode(b["spatial"][:, burn:], b["scalars"][:, burn:], b["entities"][:, burn:], style, state)[0]


def late_loss(net, arrays, cfg, device):
    b = to_device(arrays, device)
    burn = cfg["burn_in"]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        flat = {k: b[k][:, burn:].flatten(0, 1) for k in (*FLAT, "returns", "command_weight")}
        # The critic keeps RL's scale: no value loss.
        return imitation_loss(net, encode(net, b, burn), flat, LossWeights(value=0.0))


def tech_odds(net, game, cfg, device):
    """At each first tech order: the chance that the model gives it as its next order.
    And in the 10 s before: how likely it is, each step, to order more zerglings."""
    out = []
    burn = cfg["burn_in"]
    for name, at in game.events.items():
        arrays = {k: v[None] for k, v in game.slice(max(0, at - burn - 56), burn + 57).items()}
        b = to_device(arrays, device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            enc = encode(net, b, burn)
            context = torch.tanh(net.context_init(enc.core))
            p = net.ability_logits(enc, context, b["available"][0, burn:]).float().softmax(-1)
        row = p[-1]
        out.append((name, (row[ABILITY[name]] / (1 - row[0]).clamp(min=1e-6)).item(),
                    p[:-1, ABILITY["LARVATRAIN_ZERGLING"]].mean().item()))
    return out


def early_kl(net, ref, arrays, cfg, device):
    b = to_device(arrays, device)
    burn = cfg["burn_in"]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        flat = {k: b[k][:, burn:].flatten(0, 1) for k in FLAT}
        with torch.no_grad():
            ref_enc = encode(ref, b, burn)
        return policy_eval(net, encode(net, b, burn), flat, ref, ref_enc).kl.mean()


def usable(path, cfg):
    with np.load(path) as d:
        meta = json.loads(str(d["meta"]))
    return meta["game_time"] > cfg["switch_seconds"] + 60 and (not cfg["only_wins"] or meta["result"] == "Victory")


def main():
    cfg = tomllib.loads(Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_suffix(".toml")).read_text())
    stopping = []
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stopping.append(1))
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(cfg["start"], map_location="cpu")
    net, ref = (CommandNet(NetConfig(**ck["net_cfg"])).to(device) for _ in range(2))
    net.load_state_dict(ck["net"])
    ref.load_state_dict(torch.load(cfg["reference"], map_location="cpu")["net"])
    ref.requires_grad_(False)

    seen = set()

    def new_files():
        """Usable recordings that weren't there at the last look."""
        found = [p for d in cfg["games"] for p in sorted(Path(d).glob("*.npz")) if ".tmp" not in p.name and p not in seen]
        seen.update(found)
        return [p for p in found if usable(p, cfg)]

    files = new_files()
    held = [p for p in files if str(p) in cfg["held_out"]]
    files = [p for p in files if p not in held]
    if len(held) != len(cfg["held_out"]):
        raise FileNotFoundError("A held-out game is missing")
    print(f"{len(files)} late games to train on, {len(held)} held out", flush=True)
    early = Early(cfg["rollouts"], cfg, rng)
    print(f"early play: {sum(len(p['cell']) for p in early.pieces)} steps", flush=True)
    checks = Late(held, cfg, rng, len(held))
    checks.cfg = dict(cfg, tech_fraction=0.0, tech_weight=1.0)
    late_checks = [checks.batch() for _ in range(20)]
    early_checks = [early.batch(held=True) for _ in range(10)]
    tech_checks = [g for g in checks.games if g.events]
    late = Late(files, cfg, rng, cfg["pool_games"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)

    def save(name, update, scores):
        new = {k: v for k, v in ck.items() if k not in ("optimizer", "scheduler")}
        torch.save(dict(new, net=net.state_dict(), late_update=update, scores=scores), out / "tmp.pt")
        (out / "tmp.pt").replace(out / name)

    def validate(update):
        # LSTM backward needs train mode, and the network has no dropout: no eval() needed.
        with torch.no_grad():
            rows = [late_loss(net, a, cfg, device)[1] for a in late_checks]
            m = {k: float(np.mean([r[k] for r in rows])) for k in
                 ("ability", "selection", "target", "acc_which", "acc_ability_cmd")}
            m["kl_early"] = float(np.mean([early_kl(net, ref, a, cfg, device).item() for a in early_checks]))
            odds = [o for g in tech_checks for o in tech_odds(net, g, cfg, device)]
            for name in cfg["tech"]:
                if got := [p for n, p, _ in odds if n == name]:
                    m[f"p_{name}"] = float(np.mean(got))
            m["zerglings_before_tech"] = float(np.mean([z for _, _, z in odds]))
        # The target error is too noisy on this few games to choose a checkpoint by.
        m["score"] = m["ability"] + m["selection"] - float(np.mean([p for _, p, _ in odds]))
        print(time.strftime("%T"), f"VALIDATION {update}:", " ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        with open(out / "log.jsonl", "a") as f:
            print(json.dumps(dict(m, update=update)), file=f)
        return m

    best = validate(0)["score"]
    recent, started = [], time.time()
    for update in range(1, cfg["updates"] + 1):
        opt.zero_grad(set_to_none=True)
        loss, stats = late_loss(net, late.batch(), cfg, device)
        loss.backward()
        kl = early_kl(net, ref, early.batch(), cfg, device)
        (cfg["hold"] * kl).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        recent.append((stats["ability"] + stats["selection"] + stats["target"], kl.item()))
        if update % cfg["swap_every"] == 0:
            late.swap()
        if update % 50 == 0:
            a, b = np.mean(recent, 0)
            recent = []
            print(f"update {update}: late loss {a:.3f}, early KL {b:.4f}, "
                  f"{(time.time() - started) / update:.2f} s an update", flush=True)
        if update % 100 == 0 and (added := new_files()):
            late.files += added
            print(f"{len(added)} new late games", flush=True)
        if update % cfg["validate_every"] == 0 or update == cfg["updates"] or stopping:
            m = validate(update)
            save("latest.pt", update, m)
            if m["score"] < best:
                best = m["score"]
                save("best.pt", update, m)
        if stopping:
            break


if __name__ == "__main__":
    main()
