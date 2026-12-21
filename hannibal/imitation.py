"""Imitation (behaviour cloning) on recorded teacher games.

A decompressed game takes about 250 MB, so games are not all held in memory: a pool of
`pool_games` games is, and one of them is swapped for another recording every
`swap_every` batches, on a background thread. Each batch is `batch_size` sequences of
`burn_in + seq_len` steps cut from random games of the pool. The burn-in steps run the
LSTM without gradients, so a sequence that starts mid-game does not start from a blank
memory.
"""

from __future__ import annotations

import json
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from sc2.ids.unit_typeid import UnitTypeId

from hannibal.actions import ABILITIES, ACTION_API_VERSION, END_STEP, MAX_COMMANDS, N_ABILITIES
from hannibal.command_net import CommandNet, LossWeights, NetConfig, count_parameters, imitation_loss
from hannibal.demos import HELD_OUT_DIR, Demo
from hannibal.observation import N_OWN_TOKENS

WIN_REWARD, LOSS_REWARD, TIE_REWARD = 10.0, -10.0, 0.0
RESULT_REWARD = {"Victory": WIN_REWARD, "Defeat": LOSS_REWARD}
# These structures normally require one successful build to unlock their units
# or upgrades. A teacher can keep requesting one while the student delays it.
SINGLE_TECH_BUILDINGS = {
    UnitTypeId.SPAWNINGPOOL, UnitTypeId.ROACHWARREN, UnitTypeId.BANELINGNEST,
    UnitTypeId.HYDRALISKDEN, UnitTypeId.LURKERDENMP, UnitTypeId.INFESTATIONPIT,
    UnitTypeId.SPIRE, UnitTypeId.NYDUSNETWORK, UnitTypeId.ULTRALISKCAVERN,
}


@dataclass
class ImitationConfig:
    data_dir: str = "data/demos"
    out_dir: str = "checkpoints/arch5"
    teachers: list[str] = field(default_factory=list)  # style index = position + 1
    demo_teachers: list[str] = field(default_factory=list)  # optional subset, preserving style indices
    batch_size: int = 8
    seq_len: int = 32
    burn_in: int = 16
    start_fraction: float = 0.10
    opening_fraction: float = 0.20
    style_dropout: float = 0.25
    correction_dir: str = ""
    correction_fraction: float = 0.30
    correction_repeat_window: int = 4  # max gap in steps within a repeated tech request
    correction_repeat_all: bool = False  # weight repeats of every order, not only tech buildings
    correction_repeat_power: float = 1.0  # n repeats weigh n ** (1 - power) labels together
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    gamma: float = 0.999
    pool_games: int = 8
    swap_every: int = 20
    updates: int = 20000
    validate_every: int = 500
    validation_batches: int = 20
    checkpoint_every: int = 1000
    patience: int = 6           # validations without improvement before stopping
    seed: int = 0
    resume: bool = True
    init_from: str = ""         # weights to start a new run from (when there's nothing to resume)


def _fit_k(array: np.ndarray, k: int, fill: Any) -> np.ndarray:
    have = array.shape[1]
    if have == k:
        return array
    if have > k:
        return array[:, :k]
    pad = np.full((array.shape[0], k - have, *array.shape[2:]), fill, dtype=array.dtype)
    return np.concatenate([array, pad], 1)


def construction_request_weights(ability: np.ndarray, repeat_window: int, every_ability: bool = False,
                                 power: float = 1.0) -> np.ndarray:
    """Give a burst of repeated tech construction requests the weight of one label.

    every_ability treats bursts of any order this way, not only tech buildings. A burst
    of n requests weighs n ** (1 - power) labels in all: 1 with power 1, sqrt(n) with 0.5.

    Compute over the complete trajectory before sampling windows. Requests may use
    different workers or nearby placement points while the same tech is missing.
    Without every_ability, expansions, production, defenses and creep keep their weight.
    END labels always do.
    """
    weights = np.ones(ability.shape, dtype=np.float32)
    if repeat_window <= 0:
        return weights
    live = np.logical_and.accumulate(ability != END_STEP, axis=1)
    for index, spec in enumerate(ABILITIES):
        if index == END_STEP or not (every_ability or
                                     spec.kind == "build" and spec.builds in SINGLE_TECH_BUILDINGS):
            continue
        steps, slots = np.nonzero((ability == index) & live)
        # A chain of requests separated by at most repeat_window steps represents
        # one outstanding construction goal. A later request starts a new burst.
        boundaries = np.flatnonzero(np.diff(steps) > repeat_window) + 1
        for burst in np.split(np.arange(len(steps)), boundaries):
            if len(burst) > 1:
                weights[steps[burst], slots[burst]] = len(burst) ** -power
    return weights


class GameData:
    """One recorded game, decompressed and ready to slice."""

    def __init__(self, path: Path, style: int, gamma: float, repeat_window: int = 0,
                 repeat_all: bool = False, repeat_power: float = 1.0):
        demo = Demo(path)
        a = demo.arrays
        self.path = path
        self.meta = demo.meta
        self.style = style
        self.spatial = a["spatial"]            # uint8
        self.scalars = a["scalars"]            # fp16
        self.entities = a["entities"]          # fp16
        self.available = a["available"]        # packed bits
        # Recordings made with another K: trim or pad the command axis to this K (a
        # step with more commands than K loses its last ones, as the teacher would).
        k = MAX_COMMANDS
        self.ability = _fit_k(a["ability"], k, END_STEP)
        self.command_weight = (construction_request_weights(self.ability, repeat_window, repeat_all, repeat_power)
                               if repeat_window > 0 else None)
        self.units = _fit_k(a["units"], k, 0)                # packed bits
        self.target_kind = _fit_k(a["target_kind"], k, 0)
        self.target_token = _fit_k(a["target_token"], k, -1)
        self.cell = _fit_k(a["cell"], k, -1)
        self.sub = _fit_k(a["sub"], k, -1)
        self.queued = _fit_k(a["queued"], k, False)
        reward = a["reward"].astype(np.float64).copy()
        reward[-1] += RESULT_REWARD.get(self.meta.get("result", ""), TIE_REWARD)
        returns = np.zeros_like(reward)
        running = 0.0
        for t in range(len(reward) - 1, -1, -1):
            running = reward[t] + gamma * running
            returns[t] = running
        self.returns = returns.astype(np.float32)

    def __len__(self) -> int:
        return len(self.returns)

    def slice(self, start: int, length: int) -> dict[str, np.ndarray]:
        s = slice(start, start + length)
        arrays = {
            "spatial": self.spatial[s],
            "scalars": self.scalars[s],
            "entities": self.entities[s],
            "available": np.unpackbits(self.available[s], axis=-1, count=N_ABILITIES).astype(bool),
            "ability": self.ability[s].astype(np.int64),
            "units": np.unpackbits(self.units[s], axis=-1, count=N_OWN_TOKENS).astype(bool),
            "target_kind": self.target_kind[s].astype(np.int64),
            "target_token": self.target_token[s].astype(np.int64),
            "cell": self.cell[s].astype(np.int64),
            "sub": self.sub[s].astype(np.int64),
            "queued": self.queued[s],
            "returns": self.returns[s],
        }
        if self.command_weight is not None:
            arrays["command_weight"] = self.command_weight[s]
        return arrays


def demo_files(root: Path, held_out: bool) -> list[Path]:
    """Recordings of the current API version, training or held-out."""
    files = []
    for path in sorted(root.rglob("*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        if (HELD_OUT_DIR in path.relative_to(root).parts) != held_out:
            continue
        files.append(path)
    return files


def _meta(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["meta"]))


class GamePool:
    def __init__(self, files: list[Path], teachers: list[str], size: int, gamma: float, rng: random.Random,
                 repeat_window: int = 0, demo_teachers: list[str] | None = None,
                 repeat_all: bool = False, repeat_power: float = 1.0):
        self.teachers = teachers
        self.demo_teachers = set(demo_teachers or teachers)
        self.gamma = gamma
        self.rng = rng
        self.repeat_window = repeat_window
        self.repeat_all, self.repeat_power = repeat_all, repeat_power
        self.files = [f for f in files if self._usable(f)]
        if not self.files:
            raise RuntimeError("no usable recordings")
        self.games: list[GameData] = [self._load(f) for f in rng.sample(self.files, min(size, len(self.files)))]
        self._next: GameData | None = None
        self._thread: threading.Thread | None = None

    def _usable(self, path: Path) -> bool:
        try:
            meta = _meta(path)
        except Exception as error:
            logger.warning(f"skipping {path}: {error}")
            return False
        return meta.get("api_version") == ACTION_API_VERSION and meta.get("teacher") in self.demo_teachers

    def _load(self, path: Path) -> GameData:
        style = self.teachers.index(_meta(path)["teacher"]) + 1
        return GameData(path, style, self.gamma, self.repeat_window, self.repeat_all, self.repeat_power)

    def refresh_files(self, files: list[Path]) -> None:
        known = set(self.files)
        self.files += [f for f in files if f not in known and self._usable(f)]
        self.files = [f for f in self.files if f.exists()]

    def swap(self) -> None:
        """Replace a random game with the one loaded in the background, and start
        loading the next."""
        if self._thread is not None and not self._thread.is_alive():
            if self._next is not None:
                self.games[self.rng.randrange(len(self.games))] = self._next
            self._next = None
            self._thread = None
        if self._thread is None and len(self.files) > len(self.games):
            loaded = {g.path for g in self.games}
            choices = [f for f in self.files if f not in loaded]
            path = self.rng.choice(choices)

            def load() -> None:
                try:
                    self._next = self._load(path)
                except Exception as error:      # a recording deleted by the ring, say
                    logger.warning(f"could not load {path}: {error}")

            self._thread = threading.Thread(target=load, daemon=True)
            self._thread.start()

    def batch(self, batch_size: int, length: int, *, opening: bool = False, initial: bool = False) -> tuple[dict[str, np.ndarray], np.ndarray]:
        parts, styles = [], []
        usable = [game for game in self.games if len(game) >= length]
        if not usable:
            raise ValueError(f"No loaded game has {length} steps")
        for _ in range(batch_size):
            game = self.rng.choice(usable)
            # Sample whole windows to preserve the natural rate of idle frames.
            last = min(len(game) - length, 1008) if opening else len(game) - length
            start = 0 if initial else self.rng.randint(0, last)
            parts.append(game.slice(start, length))
            styles.append(game.style)
        out = {k: np.stack([p[k] for p in parts]) for k in parts[0]}
        return out, np.array(styles, dtype=np.int64)


def sample_batch(pool: GamePool, cfg: ImitationConfig, *, initial: bool = False,
                 opening: bool = False, dropout: float = 0.0):
    # A true episode start has no preceding history. Supervise frame zero
    # with a blank recurrent state, retaining burn-in only for mid-game cuts.
    length = cfg.seq_len if initial else cfg.seq_len + cfg.burn_in
    arrays, styles = pool.batch(cfg.batch_size, length, initial=initial, opening=opening)
    for i in range(len(styles)):
        if dropout and pool.rng.random() < dropout:
            styles[i] = 0
    return arrays, styles


def to_device(arrays: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in arrays.items():
        t = torch.from_numpy(np.ascontiguousarray(v))
        if k == "spatial":
            t = t.to(device, non_blocking=True).float().div_(255.0)
        elif k in ("scalars", "entities"):
            t = t.to(device, non_blocking=True).float()
        else:
            t = t.to(device, non_blocking=True)
        out[k] = t
    return out


def step(net: CommandNet, arrays: dict[str, np.ndarray], styles: np.ndarray, cfg: ImitationConfig,
         weights: LossWeights, device: torch.device) -> tuple[torch.Tensor, dict[str, float]]:
    b = to_device(arrays, device)
    style = torch.from_numpy(styles).to(device)
    burn = max(0, b["scalars"].shape[1] - cfg.seq_len)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        state = None
        if burn:
            with torch.no_grad():
                _, state = net.encode(b["spatial"][:, :burn], b["scalars"][:, :burn], b["entities"][:, :burn], style)
        enc, _ = net.encode(b["spatial"][:, burn:], b["scalars"][:, burn:], b["entities"][:, burn:], style, state)
        flat = {k: b[k][:, burn:].flatten(0, 1) for k in
                ("available", "ability", "units", "target_kind", "target_token", "cell", "sub", "queued", "returns")}
        if "command_weight" in b:
            flat["command_weight"] = b["command_weight"][:, burn:].flatten(0, 1)
        return imitation_loss(net, enc, flat, weights)


def _mean(stats: list[dict[str, float]]) -> dict[str, float]:
    return {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}


def save_weights(payload: dict, path: Path) -> None:
    """A failed write must leave the previous checkpoint resumable."""
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def initial_command_probability(net, arrays, styles, device):
    """Probability of the recorded first ability with a fresh LSTM state."""
    b = to_device({k: v[:, :1] for k, v in arrays.items()}, device)
    enc, _ = net.encode(b["spatial"], b["scalars"], b["entities"], torch.from_numpy(styles).to(device))
    context = torch.tanh(net.context_init(enc.core))
    logits = net.ability_logits(enc, context, b["available"][:, 0])
    return logits.softmax(-1).gather(1, b["ability"][:, 0, :1]).mean().item()


def train(cfg: ImitationConfig, weights: LossWeights | None = None, net_cfg: NetConfig | None = None,
          log_path: Path | None = None, stop_requested: Callable[[], bool] | None = None) -> Path:
    weights = weights or LossWeights()
    if not (0 <= cfg.start_fraction <= 1 - cfg.opening_fraction <= 1
            and 0 <= cfg.style_dropout <= 1 and 0 <= cfg.correction_fraction <= 1):
        raise ValueError("Invalid imitation sampling fractions")
    if cfg.correction_repeat_window < 0:
        raise ValueError("correction_repeat_window must be non-negative")
    if not set(cfg.demo_teachers).issubset(cfg.teachers):
        raise ValueError("demo_teachers must be a subset of the ordered teacher list")
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(cfg.data_dir)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    net_cfg = net_cfg or NetConfig(n_styles=len(cfg.teachers) + 1)
    net = CommandNet(net_cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    update, best, stale = 0, float("inf"), 0
    latest = out / "imitation_latest.pt"
    if cfg.resume and latest.exists():
        ck = torch.load(latest, map_location="cpu")
        if ck["teachers"] != cfg.teachers:
            raise ValueError("Resume requires the same ordered teacher list")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        update, best, stale = ck["update"], ck["best"], ck.get("stale", 0)
        logger.info(f"resumed from {latest} at update {update}")
    elif cfg.init_from:
        ck = torch.load(cfg.init_from, map_location="cpu")
        if ck["teachers"] != cfg.teachers:
            raise ValueError("Initial weights require the same ordered teacher list")
        net.load_state_dict(ck["net"])
        logger.info(f"started from the weights in {cfg.init_from}")
    logger.info(f"CommandNet: {count_parameters(net) / 1e6:.2f} M parameters on {device}")

    train_pool = GamePool(demo_files(root, held_out=False), cfg.teachers, cfg.pool_games, cfg.gamma, rng,
                          demo_teachers=cfg.demo_teachers)
    val_pool = GamePool(demo_files(root, held_out=True), cfg.teachers, cfg.pool_games, cfg.gamma,
                        random.Random(cfg.seed + 1), demo_teachers=cfg.demo_teachers)
    logger.info(f"{len(train_pool.files)} training games, {len(val_pool.files)} held-out games")
    corrections = None
    if cfg.correction_dir:
        corrections = GamePool(demo_files(Path(cfg.correction_dir), held_out=False), cfg.teachers,
                               2, cfg.gamma, random.Random(cfg.seed + 2), cfg.correction_repeat_window,
                               demo_teachers=cfg.demo_teachers, repeat_all=cfg.correction_repeat_all,
                               repeat_power=cfg.correction_repeat_power)
    # Keep natural, opening and unconditioned validation examples fixed.
    val_batches = [sample_batch(val_pool, cfg, initial=i % 10 == 0,
                                opening=i % 10 in (1, 2), dropout=cfg.style_dropout)
                   for i in range(cfg.validation_batches)]
    del val_pool

    log = open(log_path, "a") if log_path else None
    recent: list[dict[str, float]] = []
    started = time.time()
    first_update = update
    while update < cfg.updates and stale < cfg.patience and not (stop_requested and stop_requested()):
        net.train()
        pool = corrections if corrections and rng.random() < cfg.correction_fraction else train_pool
        draw = rng.random()
        arrays, styles = sample_batch(pool, cfg, initial=draw < cfg.start_fraction,
                                      opening=draw < cfg.start_fraction + cfg.opening_fraction,
                                      dropout=cfg.style_dropout)
        loss, stats = step(net, arrays, styles, cfg, weights, device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        stats["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip, error_if_nonfinite=True))
        opt.step()
        update += 1
        recent.append(stats)
        if update % cfg.swap_every == 0:
            train_pool.swap()
            if corrections:
                corrections.swap()
        if update % 50 == 0:
            m = _mean(recent)
            recent = []
            logger.info(f"update {update}: loss {sum(m[k] for k in ('ability', 'selection', 'target')):.3f} "
                        + " ".join(f"{k} {v:.3f}" for k, v in m.items())
                        + f" | {(time.time() - started) / (update - first_update):.2f} s/update")
            if log:
                log.write(json.dumps({"update": update, "split": "train", **m}) + "\n")
                log.flush()
        if update % cfg.validate_every == 0 or update in (250, cfg.updates):
            train_pool.refresh_files(demo_files(root, held_out=False))
            net.eval()
            with torch.no_grad():
                val = _mean([step(net, a, s, cfg, weights, device)[1] for a, s in val_batches])
                val["p_first_command"] = float(np.mean([
                    initial_command_probability(net, a, s, device) for a, s in val_batches[::10]
                ]))
            score = val["ability"] + val["selection"] + val["target"]
            logger.info(f"GPU peak allocated {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
            logger.info(f"VALIDATION {update}: score {score:.4f} " + " ".join(f"{k} {v:.3f}" for k, v in val.items()))
            if log:
                log.write(json.dumps({"update": update, "split": "val", "score": score, **val}) + "\n")
                log.flush()
            if score < best:
                best, stale = score, 0
                save_weights({"net": net.state_dict(), "net_cfg": net_cfg.__dict__, "teachers": cfg.teachers,
                            "update": update, "val": val}, out / "imitation_best.pt")
            else:
                stale += 1
            if stale >= cfg.patience:
                logger.info(f"validation stopped improving for {stale} checks; stopping")
                break
        if update % cfg.checkpoint_every == 0 or update == 250:
            save_weights({"net": net.state_dict(), "opt": opt.state_dict(), "update": update, "best": best,
                        "stale": stale, "net_cfg": net_cfg.__dict__, "teachers": cfg.teachers}, latest)
    save_weights({"net": net.state_dict(), "opt": opt.state_dict(), "update": update, "best": best,
                "stale": stale, "net_cfg": net_cfg.__dict__, "teachers": cfg.teachers}, latest)
    if log:
        log.close()
    return out / "imitation_best.pt"
