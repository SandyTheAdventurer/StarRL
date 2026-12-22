"""PPO for arch5, from the imitation weights (the arch5 design document, "From imitation
to RL").

CommandAgent plays with the command network as the Student does, records what it played,
and trains with PPO. It has the interface train.py drives StarAgent through (share_learner,
apply_curriculum, pop_stats, checkpoints, the rollout buffer), so the curriculum, Elo,
self-play against snapshots ("Scipio") and the alag logging work unchanged; train.toml's
[model] arch picks it.

What differs from arch4's PPO:
- The policy starts from the imitation weights, and a KL term keeps it near a frozen
  copy of them (the reference), with a coefficient that decays from kl_coef_start to
  kl_coef_end over kl_decay_updates PPO updates.
- The first critic_warmup_updates updates train only the value head, so the critic fits
  the RL reward before its advantages move the policy.
- A step's action is its whole command list: the log-probability is the sum over its
  commands (hannibal/command_net.py, policy_eval). Store the actual sampling
  probabilities because other slots can update the shared policy mid-rollout.
- Style zero is trained by sequence-level style dropout during imitation.
"""

from __future__ import annotations

import math
import random
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from sc2.data import Result

from hannibal.actions import (
    ABILITIES,
    END_STEP,
    MAX_COMMANDS,
    N_ABILITIES,
    EncodedCommand,
    InvalidCommand,
    MapGrid,
    generic_index_map,
    pack_commands,
)
from hannibal.command_net import CommandNet, Encoded, NetConfig, policy_eval, sample_step
from hannibal.execution import execute
from hannibal.observation import N_OWN_TOKENS, observe
from hannibal.student import Student
from hannibal.teachers.base import GAME_STEP

ARCH_VERSION = 5

# Ability names for a stage's locked_actions: the AbilityId names of the command table.
ACTION_NAMES: dict[str, int] = {spec.ability.name: i for i, spec in enumerate(ABILITIES) if spec.ability}

_ABILITY_NAMES = [spec.ability.name if spec.ability else "END_STEP" for spec in ABILITIES]

# The result's reward, as in arch4: added to the last step, never scaled.
WIN_REWARD = 10.0
LOSS_REWARD = -10.0
TIE_REWARD = -8.0

# An update ends at the first minibatch whose KL from the policy that played passes this
# many times target_kl. One minibatch's estimate is noisy, so it gets some room.
KL_STOP = 1.5

# Sequences run through the network at once. A minibatch's gradients add up over groups of
# this many, so its size is limited by time and not by GPU memory.
MICRO_CHUNKS = 4

# PPO statistics that are totals or settings: a round reports their latest value.
LATEST_VALUE_STATS = frozenset({"ppo/updates_total", "ppo/learning_rate", "ppo/kl_coef"})

_STEP_KEYS = ("spatial", "scalars", "entities", "available", "ability", "units", "target_kind",
              "target_token", "cell", "sub", "queued", "style", "h", "c")


@dataclass
class _Shared:
    """What the agents sharing one network count together (see share_learner)."""
    ppo_updates_total: int = 0
    # Held while the weights change or are saved: an update can run in a thread (actors.py).
    lock: Any = field(default_factory=threading.Lock)


class Rollout:
    """The steps played since the last PPO update, compact, on the CPU. A finished game
    stays and the next game's steps follow it; dones mark where games end."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.steps: list[dict[str, np.ndarray]] = []
        self.rewards: list[float] = []
        self.dones: list[float] = []
        self.values: list[float] = []

    def __len__(self) -> int:
        return len(self.steps)

    def add(self, step: dict[str, np.ndarray], value: float) -> None:
        self.steps.append(step)
        self.rewards.append(0.0)       # settled by the next observation, or by on_end
        self.dones.append(0.0)
        self.values.append(value)

    def drop_unfinished(self) -> None:
        """Drop the steps after the last finished game (a game that crashed), so they are
        never joined to the next game's."""
        done_at = [i for i, d in enumerate(self.dones) if d > 0.5]
        keep = done_at[-1] + 1 if done_at else 0
        for values in (self.steps, self.rewards, self.dones, self.values):
            del values[keep:]


def gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, bootstrap: float,
        gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float64)
    last = 0.0
    for t in range(T - 1, -1, -1):
        mask = 1.0 - dones[t]
        next_value = values[t + 1] if t + 1 < T else bootstrap
        delta = rewards[t] + gamma * next_value * mask - values[t]
        last = delta + gamma * lam * last * mask
        advantages[t] = last
    return advantages, advantages + values


def sequence_chunks(T: int, seq_len: int, dones: np.ndarray) -> list[tuple[int, int]]:
    """Split [0, T) into chunks of at most seq_len that never cross a game's end."""
    bounds = set(range(0, T, seq_len))
    bounds.update(int(d) + 1 for d in np.nonzero(dones > 0.5)[0] if d + 1 < T)
    starts = sorted(bounds)
    return [(s, starts[i + 1] if i + 1 < len(starts) else T) for i, s in enumerate(starts)]


def _subset(enc: Encoded, idx: torch.Tensor) -> Encoded:
    return Encoded(enc.core[idx], enc.tokens[idx], enc.token_valid[idx], enc.map_features[idx], enc.value[idx])


def _explained_variance(pred: np.ndarray, target: np.ndarray) -> float:
    var = float(np.var(target))
    return 0.0 if var < 1e-8 else float(1.0 - np.var(target - pred) / var)


class CommandAgent(Student):
    def __init__(self, train_mode: bool = True, name: str = "Hannibal", init_from: str | Path | None = None,
                 lr: float = 1e-4, lam: float = 0.95, target_kl: float | None = 0.05, clip_range: float = 0.2,
                 max_grad_norm: float = 1.0, ppo_epochs: int = 2, vf_coef: float = 0.5,
                 lr_schedule: str | None = "constant", lr_total_updates: int = 5000, precision: str = "bf16",
                 rollout_size: int = 1024, minibatch_size: int = 256, seq_len: int = 32,
                 kl_coef_start: float = 0.1, kl_coef_end: float = 0.01, kl_decay_updates: int = 2000,
                 critic_warmup_updates: int = 50, free_style_fraction: float = 0.5, gamma: float = 0.999,
                 seed: int | None = None,
                 device: str | None = None, **_ignored: Any):
        """init_from: the imitation checkpoint. The network starts from it and the frozen
        reference is it; load_checkpoint then replaces the network's weights on a resume.
        Other keyword arguments (StarAgent's, which train.py may pass) are ignored."""
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if init_from is None:
            raise ValueError("CommandAgent needs init_from, the imitation checkpoint ([model] init_from)")
        ck = torch.load(init_from, map_location=dev)
        net_cfg = NetConfig(**ck["net_cfg"])
        net = CommandNet(net_cfg).to(dev)
        net.load_state_dict(ck["net"])
        net.eval()
        seed = seed if seed is not None else random.randrange(2**31)
        super().__init__(net, style=0, greedy=False, seed=seed)
        self.name = name
        self.net_cfg = net_cfg
        self.teachers: list[str] = list(ck.get("teachers", []))
        self.init_from = str(init_from)
        self.train_mode = bool(train_mode)
        self.use_amp = precision == "bf16" and dev.type == "cuda"

        self.lam, self.target_kl, self.clip_range = lam, target_kl, clip_range
        self.max_grad_norm, self.ppo_epochs, self.vf_coef = max_grad_norm, ppo_epochs, vf_coef
        self.rollout_size, self.seq_len = rollout_size, seq_len
        self.chunks_per_minibatch = max(1, minibatch_size // seq_len)
        self.minibatch_size = minibatch_size
        self.kl_coef_start, self.kl_coef_end, self.kl_decay_updates = kl_coef_start, kl_coef_end, kl_decay_updates
        self.critic_warmup_updates = critic_warmup_updates
        if not 0.0 <= free_style_fraction <= 1.0:
            raise ValueError("free_style_fraction must be in [0, 1]")
        self.free_style_fraction = free_style_fraction
        self.gamma = gamma
        self._gamma_base = gamma
        self.ent_coef = 0.001
        self.shaping_scale = 1.0
        self._locked = np.zeros(0, dtype=np.int64)
        self._base_lr = lr
        self.lr_schedule, self.lr_total_updates = lr_schedule, lr_total_updates

        self.rollout_buffer = Rollout()
        self._update_stats: list[dict[str, float]] = []
        self._episode_stats: dict[str, float] = {}
        self.round_number = 0
        self.ref_net: CommandNet | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: Any = None
        self._shared = _Shared()
        if self.train_mode:
            ref = CommandNet(net_cfg).to(dev)
            ref.load_state_dict(ck["net"])
            ref.eval()
            for p in ref.parameters():
                p.requires_grad_(False)
            self.ref_net = ref
            self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
            if lr_schedule == "linear":
                self.scheduler = torch.optim.lr_scheduler.LinearLR(
                    self.optimizer, start_factor=1.0, end_factor=0.1, total_iters=lr_total_updates)
            elif lr_schedule == "cosine":
                self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer, T_max=lr_total_updates, eta_min=lr / 10)
            elif lr_schedule not in (None, "constant"):
                raise ValueError(f"lr_schedule must be constant, cosine or linear, not {lr_schedule!r}")
        self._pending_update = False
        self._reset_game()

    # ----- the interface train.py uses -------------------------------------------

    def share_learner(self, learner: "CommandAgent") -> None:
        """Play with and train learner's network (for parallel games): the network, the
        reference, the optimizer and the update counter are shared by reference; the
        rollout, the LSTM state and the per-game statistics stay this agent's."""
        if not self.train_mode or not learner.train_mode:
            raise ValueError("share_learner joins two training agents")
        for attr in ("net", "ref_net", "optimizer", "scheduler", "_shared", "net_cfg", "teachers", "device"):
            setattr(self, attr, getattr(learner, attr))

    def set_round_number(self, round_num: int) -> None:
        self.round_number = round_num

    def apply_curriculum(self, *, shaping_scale: float, ent_coef: float, locked_actions=(),
                         gamma: float | None = None) -> None:
        unknown = sorted(set(locked_actions) - set(ACTION_NAMES))
        if unknown:
            raise ValueError(f"Unknown ability names in locked_actions: {unknown}")
        self.shaping_scale = float(shaping_scale)
        self.ent_coef = float(ent_coef)
        self.gamma = float(gamma) if gamma is not None else self._gamma_base
        self._locked = np.array(sorted(ACTION_NAMES[n] for n in set(locked_actions)), dtype=np.int64)

    def pop_stats(self) -> dict[str, float]:
        updates, self._update_stats = self._update_stats, []
        stats, self._episode_stats = self._episode_stats, {}
        for key in dict.fromkeys(k for u in updates for k in u):
            values = [u[key] for u in updates if key in u]
            stats[key] = values[-1] if key in LATEST_VALUE_STATS else sum(values) / len(values)
        return stats

    def hyperparameters(self) -> dict[str, object]:
        return {
            "arch": ARCH_VERSION, "init_from": self.init_from, "lr": self._base_lr, "gamma": self.gamma,
            "lam": self.lam, "clip_range": self.clip_range, "vf_coef": self.vf_coef,
            "max_grad_norm": self.max_grad_norm, "target_kl": self.target_kl, "ppo_epochs": self.ppo_epochs,
            "rollout_size": self.rollout_size, "minibatch_size": self.minibatch_size, "seq_len": self.seq_len,
            "kl_coef_start": self.kl_coef_start, "kl_coef_end": self.kl_coef_end,
            "kl_decay_updates": self.kl_decay_updates, "critic_warmup_updates": self.critic_warmup_updates,
            "free_style_fraction": self.free_style_fraction,
            "lr_schedule": self.lr_schedule, "lr_total_updates": self.lr_total_updates, "amp": self.use_amp,
            "net_cfg": dict(self.net_cfg.__dict__), "teachers": self.teachers, "max_commands": MAX_COMMANDS,
        }

    def save_checkpoint(self, path: str | Path) -> None:
        ck: dict[str, Any] = {
            "arch_version": ARCH_VERSION, "rl": True, "net": self.net.state_dict(),
            "net_cfg": dict(self.net_cfg.__dict__), "teachers": self.teachers,
            "ppo_updates_total": self._shared.ppo_updates_total, "init_from": self.init_from,
        }
        if self.optimizer is not None:
            ck["optimizer"] = self.optimizer.state_dict()
        if self.scheduler is not None:
            ck["scheduler"] = self.scheduler.state_dict()
        with self._shared.lock:
            torch.save(ck, path)

    def load_checkpoint(self, path: str | Path, load_optimizer: bool = True, load_scheduler: bool = True) -> None:
        """An RL snapshot (save_checkpoint) or an imitation checkpoint."""
        ck = torch.load(path, map_location=self.device)
        version = ck.get("arch_version", ARCH_VERSION)
        if version != ARCH_VERSION:
            raise ValueError(f"{path} was saved by architecture {version}; this agent is arch{ARCH_VERSION}")
        self.net.load_state_dict(ck["net"])
        if not ck.get("rl"):
            return
        self._shared.ppo_updates_total = int(ck.get("ppo_updates_total", 0))
        if load_optimizer and self.optimizer is not None and "optimizer" in ck:
            self.optimizer.load_state_dict(ck["optimizer"])
        if load_scheduler and self.scheduler is not None and ck.get("scheduler") is not None:
            self.scheduler.load_state_dict(ck["scheduler"])

    # ----- playing ---------------------------------------------------------------

    def _reset_game(self) -> None:
        self._state = None
        self._last_step = False
        self._reward_sum = 0.0
        self._steps = 0
        self.stats = Counter()
        self._orders: Counter[str] = Counter()

    def pick_style(self) -> int:
        """A game's style: 0 ("no teacher") in free_style_fraction of the games, so RL
        improves one policy of its own and not only the teachers' niches; a random
        teacher's otherwise."""
        if not self.teachers or self.rng.random() < self.free_style_fraction:
            return 0
        return self.rng.randint(1, len(self.teachers))

    async def on_start(self) -> None:
        self.client.game_step = GAME_STEP
        self.grid = MapGrid.from_game_info(self.game_info)
        self._index_map = generic_index_map(self.game_data)
        self.reset_cumulative_stats()
        self._reset_game()
        self.style = torch.tensor([self.pick_style()], device=self.device)
        # The buffer carries over from the last game; if it filled then, update now.
        self._pending_update = self.train_mode and len(self.rollout_buffer) >= self.rollout_size

    async def on_step(self, iteration: int) -> None:
        assert self.grid is not None
        observation, context = await observe(self, self.grid, self._index_map)
        self.context = context
        reward = self.shaping_scale * self._compute_step_reward()
        if self._last_step:
            self._reward_sum += reward
            if self.train_mode and len(self.rollout_buffer):
                self.rollout_buffer.rewards[-1] += reward

        dev = self.device
        state_in = self._state
        available_np = context.availability_bits()
        if self._locked.size:
            available_np[:, self._locked] = False

        def tensor(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(a).to(dev).float().unsqueeze(0).unsqueeze(0)

        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.use_amp):
            enc, self._state = self.net.encode(tensor(observation.spatial), tensor(observation.scalars),
                                               tensor(observation.entities), self.style, state_in)
            value = float(enc.value[0].float())
        if self._pending_update:
            # This observation's value bootstraps the rollout, whose last step it follows.
            self.ppo_update(bootstrap=value)
            self._pending_update = False
            # Sampling must use a consistent encoder, critic and decoder.
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.use_amp):
                enc, self._state = self.net.encode(tensor(observation.spatial), tensor(observation.scalars),
                                                   tensor(observation.entities), self.style, state_in)
                value = float(enc.value[0].float())
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.use_amp):
            available = torch.from_numpy(available_np).to(dev)
            info: dict[str, float] = {}
            sampled = sample_step(self.net, enc, available, greedy=self.greedy, generator=self.generator, info=info)

        encoded: list[EncodedCommand] = []
        for s in sampled:
            command_code = EncodedCommand(s.ability, s.units, s.target_kind, s.target_token, s.cell, s.sub, s.queued)
            encoded.append(command_code)
            self._orders[_ABILITY_NAMES[s.ability]] += 1
            try:
                command = context.decode(command_code)
                context.encode(command)
            except (InvalidCommand, IndexError, ValueError):
                self.stats["invalid"] += 1
                continue
            if await execute(self, self.grid, command):
                self.stats["executed"] += 1
            else:
                self.stats["not_executed"] += 1
        self.stats["commands"] += len(sampled)
        self._steps += 1
        self._last_step = True

        if self.train_mode:
            packed = pack_commands(encoded, N_OWN_TOKENS)
            if state_in is None:
                h = c = np.zeros(self.net_cfg.d_core, dtype=np.float16)
            else:
                h = state_in[0][0, 0].float().cpu().numpy().astype(np.float16)
                c = state_in[1][0, 0].float().cpu().numpy().astype(np.float16)
            self.rollout_buffer.add({
                "spatial": np.round(np.clip(observation.spatial, 0.0, 1.0) * 255).astype(np.uint8),
                "scalars": observation.scalars.astype(np.float16),
                "entities": observation.entities.astype(np.float16),
                "available": np.packbits(available_np, axis=-1),
                "ability": packed["ability"],
                "units": np.packbits(packed["units"], axis=-1),
                "target_kind": packed["target_kind"],
                "target_token": packed["target_token"],
                "cell": packed["cell"],
                "sub": packed["sub"],
                "queued": packed["queued"],
                "log_prob": np.array(info["end_log_prob"] + sum(s.log_prob for s in sampled), dtype=np.float32),
                "style": np.array(int(self.style[0]), dtype=np.int64),
                "h": h, "c": c,
            }, value)
            if len(self.rollout_buffer) >= self.rollout_size:
                self._pending_update = True

    async def on_end(self, game_result: Result) -> None:
        final = {Result.Victory: WIN_REWARD, Result.Defeat: LOSS_REWARD}.get(game_result, TIE_REWARD)
        if self.train_mode and self._last_step and len(self.rollout_buffer):
            self.rollout_buffer.rewards[-1] += final
            self.rollout_buffer.dones[-1] = 1.0
        metrics = self._prev_metrics or {}
        steps = max(1, self._steps)
        commands = self.stats["commands"]
        self._episode_stats = {
            "env/final_reward": float(final),
            "env/final_potential": self.final_potential(),
            "env/trade_balance": metrics.get("value_killed", 0.0) - metrics.get("value_lost", 0.0),
            "env/friendly_fire": metrics.get("friendly_fire", 0.0),
            "env/episode_avg_reward": (self._reward_sum + final) / steps,
            "env/result": float(game_result == Result.Victory),
            "env/episode_length": float(steps),
            "env/style": float(self.style[0]),
            "env/commands_per_step": commands / steps,
            "env/invalid_rate": self.stats["invalid"] / max(1, commands),
            "env/not_executed_rate": self.stats["not_executed"] / max(1, commands),
        }
        self._state = None
        logger.info(f"{self.name} game over: {game_result.name} at {self.time / 60:.1f} min, "
                    f"style {int(self.style[0])}, {dict(self.stats)}, "
                    f"friendly fire {metrics.get('friendly_fire', 0.0):.0f}, orders {dict(self._orders.most_common(12))}")

    # ----- PPO -------------------------------------------------------------------

    def kl_coef(self) -> float:
        n = max(0, self._shared.ppo_updates_total - self.critic_warmup_updates)
        frac = min(1.0, n / max(1, self.kl_decay_updates))
        return self.kl_coef_start + (self.kl_coef_end - self.kl_coef_start) * frac

    def _batch(self, chunks: list[tuple[int, int]]) -> tuple[dict[str, torch.Tensor], torch.Tensor,
                                                              tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Chunks padded to (B, L): the step arrays on the device, the style, the LSTM
        state at each chunk's start, and the flat indices of the real (unpadded) rows."""
        steps = self.rollout_buffer.steps
        L = max(e - s for s, e in chunks)
        B = len(chunks)
        out: dict[str, np.ndarray] = {}
        for key in ("spatial", "scalars", "entities", "available", "ability", "units", "target_kind",
                    "target_token", "cell", "sub", "queued"):
            first = steps[chunks[0][0]][key]
            arr = np.zeros((B, L, *first.shape), dtype=first.dtype)
            if key == "ability":
                arr[:] = END_STEP
            elif key in ("target_token", "cell", "sub"):
                arr[:] = -1
            for b, (s, e) in enumerate(chunks):
                arr[b, :e - s] = np.stack([steps[t][key] for t in range(s, e)])
            out[key] = arr
        dev = self.device
        flat = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)   # noqa: E731
        batch = {
            "spatial": flat(out["spatial"]).float().div_(255.0),
            "scalars": flat(out["scalars"]).float(),
            "entities": flat(out["entities"]).float(),
            "available": flat(np.unpackbits(out["available"], axis=-1, count=N_ABILITIES).astype(bool)),
            "units": flat(np.unpackbits(out["units"], axis=-1, count=N_OWN_TOKENS).astype(bool)),
        }
        for key in ("ability", "target_kind", "target_token", "cell", "sub"):
            batch[key] = flat(out[key].astype(np.int64))
        batch["queued"] = flat(out["queued"])
        style = flat(np.array([int(steps[s]["style"]) for s, _ in chunks], dtype=np.int64))
        h = flat(np.stack([steps[s]["h"] for s, _ in chunks]).astype(np.float32)).unsqueeze(0)
        c = flat(np.stack([steps[s]["c"] for s, _ in chunks]).astype(np.float32)).unsqueeze(0)
        valid = np.zeros((B, L), dtype=bool)
        for b, (s, e) in enumerate(chunks):
            valid[b, :e - s] = True
        rows = torch.from_numpy(np.nonzero(valid.reshape(-1))[0]).to(dev)
        return batch, style, (h, c), rows

    def _evaluate(self, chunks: list[tuple[int, int]], with_policy: bool, with_ref: bool):
        batch, style, state, rows = self._batch(chunks)
        enc, _ = self.net.encode(batch["spatial"], batch["scalars"], batch["entities"], style, state)
        enc = _subset(enc, rows)
        flat = {k: v.flatten(0, 1)[rows] for k, v in batch.items()
                if k not in ("spatial", "scalars", "entities")}
        ref_enc = None
        if with_ref and self.ref_net is not None:
            with torch.no_grad():
                ref_enc, _ = self.ref_net.encode(batch["spatial"], batch["scalars"], batch["entities"], style, state)
                ref_enc = _subset(ref_enc, rows)
        evaluation = policy_eval(self.net, enc, flat, self.ref_net, ref_enc) if with_policy else None
        return enc, evaluation

    def ppo_update(self, bootstrap: float, segments: list[tuple[int, float]] | None = None) -> dict[str, float]:
        """Train on the rollout buffer. bootstrap is the value after its last step. If the
        buffer holds separate stretches of play one after another (hannibal/actors.py),
        segments gives each one's length and bootstrap instead."""
        buf = self.rollout_buffer
        T = len(buf)
        if T == 0 or self.optimizer is None:
            return {}
        rewards = np.array(buf.rewards, dtype=np.float64)
        values = np.array(buf.values, dtype=np.float64)
        dones = np.array(buf.dones, dtype=np.float64)
        segments = segments or [(T, bootstrap)]
        if sum(n for n, _ in segments) != T:
            raise ValueError("The segments don't add up to the rollout")
        parts, chunks, at = [], [], 0
        for n_steps, after in segments:
            s = slice(at, at + n_steps)
            after = 0.0 if dones[s][-1] > 0.5 else after
            parts.append(gae(rewards[s], values[s], dones[s], after, self.gamma, self.lam))
            chunks += [(at + a, at + b) for a, b in sequence_chunks(n_steps, self.seq_len, dones[s])]
            at += n_steps
        advantages, returns = (np.concatenate(x) for x in zip(*parts))
        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        index = {s: i for i, (s, _) in enumerate(chunks)}
        n = self.chunks_per_minibatch
        warmup = self._shared.ppo_updates_total < self.critic_warmup_updates
        kl_coef = self.kl_coef()
        dev = self.device
        autocast = lambda: torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.use_amp)  # noqa: E731

        def steps_of(group: list[tuple[int, int]]) -> np.ndarray:
            return np.concatenate([np.arange(s, e) for s, e in group])

        self.net.train()
        try:
            old_logp = np.array([float(s["log_prob"]) for s in buf.steps], dtype=np.float32)
            sums: defaultdict[str, float] = defaultdict(float)
            count = 0
            grad_norms: list[float] = []
            value_preds = values.astype(np.float32)     # for the steps an early stop leaves out
            epochs_run, stopped = 0, False
            kl_at_start: float | None = None            # how far other slots' updates moved the policy
            rng = np.random.default_rng(self._shared.ppo_updates_total)
            for epoch in range(self.ppo_epochs):
                order = rng.permutation(len(chunks))
                for g in range(0, len(order), n):
                    minibatch = [chunks[i] for i in order[g:g + n]]
                    size = sum(e - b for b, e in minibatch)
                    part: defaultdict[str, float] = defaultdict(float)     # this minibatch's means
                    preds: list[tuple[np.ndarray, np.ndarray]] = []
                    self.optimizer.zero_grad(set_to_none=True)
                    # A big minibatch doesn't fit in 4 GB: add up the gradients of small groups.
                    for m in range(0, len(minibatch), MICRO_CHUNKS):
                        group = minibatch[m:m + MICRO_CHUNKS]
                        idx = steps_of(group)
                        share = len(idx) / size
                        adv = torch.from_numpy(adv_norm[idx]).to(dev).float()
                        ret = torch.from_numpy(returns[idx]).to(dev).float()
                        with autocast():
                            enc, ev = self._evaluate(group, with_policy=not warmup, with_ref=not warmup)
                            if warmup:
                                value = self.net.value_head(enc.core.detach()).squeeze(-1).float()
                            else:
                                value = enc.value.float()
                            value_loss = F.smooth_l1_loss(value, ret)
                            loss = self.vf_coef * value_loss
                            if ev is not None:
                                old = torch.from_numpy(old_logp[idx]).to(dev)
                                log_ratio = (ev.log_prob - old).clamp(-20, 20)
                                ratio = log_ratio.exp()
                                surrogate = torch.min(ratio * adv, ratio.clamp(1 - self.clip_range, 1 + self.clip_range) * adv)
                                policy_loss = -surrogate.mean()
                                entropy = ev.entropy.mean()
                                kl_ref = ev.kl.mean()
                                loss = loss + policy_loss - self.ent_coef * entropy + kl_coef * kl_ref
                                with torch.no_grad():
                                    part["approx_kl"] += share * float(((ratio - 1) - log_ratio).mean())
                                    part["policy_loss"] += share * float(policy_loss)
                                    part["entropy"] += share * float(entropy)
                                    part["kl_ref"] += share * float(kl_ref)
                                    part["clip_frac"] += share * float(((ratio - 1).abs() > self.clip_range).float().mean())
                                    for name, total in ev.kl_parts.items():
                                        part[f"kl_ref_{name}"] += float(total) / size
                        (loss * share).backward()
                        part["value_loss"] += share * value_loss.item()
                        part["total_loss"] += share * loss.item()
                        preds.append((idx, value.detach().float().cpu().numpy()))
                    if not warmup:
                        if kl_at_start is None:
                            kl_at_start = part["approx_kl"]
                        if self.target_kl is not None and part["approx_kl"] > KL_STOP * self.target_kl:
                            # Too far from the policy that played: drop this step and the
                            # rest of the update. Checking only after an epoch lets its
                            # steps run to several times the target.
                            stopped = True
                            self.optimizer.zero_grad(set_to_none=True)
                            break
                    grad_norms.append(float(torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm, error_if_nonfinite=True)))
                    with self._shared.lock:
                        self.optimizer.step()
                    for key, mean in part.items():
                        sums[key] += mean
                    for idx, predicted in preds:
                        value_preds[idx] = predicted
                    count += 1
                if stopped:
                    break
                epochs_run += 1
        finally:
            self.net.eval()

        self._shared.ppo_updates_total += 1
        if self.scheduler is not None and not warmup:
            self.scheduler.step()
        finite = [g for g in grad_norms if math.isfinite(g)]
        stats = {f"ppo/{k}": v / max(1, count) for k, v in sums.items()}
        stats.update({
            "ppo/explained_var": _explained_variance(value_preds, returns),
            "ppo/explained_var_rollout": _explained_variance(values, returns),
            "ppo/adv_mean": float(advantages.mean()),
            "ppo/adv_std": float(advantages.std()),
            "ppo/return_mean": float(returns.mean()),
            "ppo/updates_total": float(self._shared.ppo_updates_total),
            "ppo/learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "ppo/kl_coef": kl_coef,
            "ppo/critic_warmup": float(warmup),
            "ppo/epochs": float(epochs_run),
            "ppo/gradient_steps": float(count),
            "ppo/kl_stopped": float(stopped),
            "ppo/rollout_steps": float(T),
        })
        if finite:
            stats["ppo/grad_norm"] = float(np.mean(finite))
        if kl_at_start is not None:
            stats["ppo/kl_at_start"] = kl_at_start
        self._update_stats.append(stats)
        buf.reset()
        if not count:
            # The first minibatch was already past the limit, so there are no losses to report.
            logger.info(f"{self.name}: PPO update {self._shared.ppo_updates_total} skipped on {T} steps: "
                        f"other games' updates had moved the policy KL {kl_at_start:.3f} from the one that played")
            return stats
        logger.info(f"{self.name}: PPO update {self._shared.ppo_updates_total} on {T} steps"
                    f"{' (critic warm-up)' if warmup else ''}: value {stats['ppo/value_loss']:.3f}, "
                    f"explained var {stats['ppo/explained_var']:.2f}"
                    + (f", kl_ref {stats.get('ppo/kl_ref', 0):.4f}, approx_kl {stats.get('ppo/approx_kl', 0):.4f}, "
                       f"{count} gradient steps{' (stopped on KL)' if stopped else ''}"
                       if not warmup else ""))
        return stats

