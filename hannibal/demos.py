"""Recorded teacher games for imitation learning.

DemoRecorder collects one game step by step and writes it as one compressed .npz file
when the game ends. Files live under <root>/<teacher>/; the first `held_out` games of
each teacher go to <root>/heldout/<teacher>/ instead and are never deleted. The rest is
a ring: after each write, the oldest games are deleted until the ring fits `ring_bytes`.

A file holds, for T steps:
  spatial        (T, C, 64, 64) uint8    map image, scaled by 255
  scalars        (T, S) float16
  entities       (T, N, F) float16       token rows
  token_tags     (T, N) uint64
  available      (T, N_OWN, ceil(A/8)) uint8   packed bits: own slot x ability
  ability        (T, K) int16            the step's commands, END_STEP padded
  units          (T, K, ceil(N_OWN/8)) uint8   packed selection bits
  target_kind, target_token, cell, sub, queued   (T, K)
  reward         (T,) float32            shaped reward of the step that ended at this
                                         observation (0 for the first)
  meta           JSON string: teacher, API version, map, opponent, seed, result...
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from hannibal.actions import (
    ACTION_API_VERSION,
    N_ABILITIES,
    EncodedCommand,
    StepContext,
    pack_commands,
)
from hannibal.observation import N_OWN_TOKENS, Observation

HELD_OUT_DIR = "heldout"


class DemoRecorder:
    def __init__(self, root: Path | str, teacher: str, ring_bytes: int = 6 * 1024**3, held_out: int = 10,
                 extra_meta: dict[str, Any] | None = None):
        self.root = Path(root)
        self.teacher = teacher
        self.ring_bytes = int(ring_bytes)
        self.held_out = int(held_out)
        # Saved with every game, e.g. the opponent, which the bot itself can't see.
        self.extra_meta = dict(extra_meta or {})
        self._steps: list[dict[str, np.ndarray]] = []
        self._meta: dict[str, Any] = {}

    def start(self, **meta: Any) -> None:
        self._steps = []
        self._meta = {"teacher": self.teacher, "api_version": ACTION_API_VERSION,
                      "started": time.time(), **self.extra_meta, **meta}

    def add(self, observation: Observation, context: StepContext, commands: list[EncodedCommand],
            reward: float) -> None:
        packed = pack_commands(commands, N_OWN_TOKENS)
        self._steps.append({
            "spatial": np.round(np.clip(observation.spatial, 0.0, 1.0) * 255).astype(np.uint8),
            "scalars": observation.scalars.astype(np.float16),
            "entities": observation.entities.astype(np.float16),
            "token_tags": observation.token_tags.astype(np.uint64),
            "available": np.packbits(context.availability_bits(), axis=-1),
            "ability": packed["ability"],
            "units": np.packbits(packed["units"], axis=-1),
            "target_kind": packed["target_kind"],
            "target_token": packed["target_token"],
            "cell": packed["cell"],
            "sub": packed["sub"],
            "queued": packed["queued"],
            "reward": np.array(reward, dtype=np.float32),
        })

    def __len__(self) -> int:
        return len(self._steps)

    def finish(self, result: str, **meta: Any) -> Path | None:
        """Write the game and trim the ring. Returns the file, or None for an empty game."""
        if not self._steps:
            return None
        self._meta.update(result=result, steps=len(self._steps), finished=time.time(), **meta)
        arrays = {key: np.stack([s[key] for s in self._steps]) for key in self._steps[0]}
        held = self.root / HELD_OUT_DIR / self.teacher
        held_count = len(list(held.glob("*.npz"))) if held.exists() else 0
        folder = held if held_count < self.held_out else self.root / self.teacher
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = folder / f"{stamp}-{time.time_ns() % 1_000_000:06d}.npz"
        tmp = path.with_suffix(".tmp.npz")
        payload = {"meta": np.array(json.dumps(self._meta)), **arrays}
        np.savez_compressed(tmp, allow_pickle=False, **payload)
        tmp.replace(path)
        self._steps = []
        trim_ring(self.root, self.ring_bytes)
        return path


def ring_files(root: Path | str) -> list[Path]:
    """Recorded games that the ring may delete, oldest first."""
    root = Path(root)
    files = [p for p in root.glob("*/*.npz") if p.parent.name != HELD_OUT_DIR and not p.name.endswith(".tmp.npz")]
    return sorted(files, key=lambda p: p.stat().st_mtime)


def trim_ring(root: Path | str, ring_bytes: int) -> list[Path]:
    """Delete the oldest ring games until the ring fits. Returns the deleted files."""
    files = ring_files(root)
    sizes = [p.stat().st_size for p in files]
    total = sum(sizes)
    deleted = []
    for path, size in zip(files, sizes):
        if total <= ring_bytes:
            break
        path.unlink(missing_ok=True)
        total -= size
        deleted.append(path)
    return deleted


class Demo:
    """One recorded game, loaded."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as data:
            self.meta: dict[str, Any] = json.loads(str(data["meta"]))
            self.arrays: dict[str, np.ndarray] = {k: data[k] for k in data.files if k != "meta"}

    def __len__(self) -> int:
        return len(self.arrays["reward"])

    def spatial(self, t: int) -> np.ndarray:
        return self.arrays["spatial"][t].astype(np.float32) / 255.0

    def available(self, t: int) -> np.ndarray:
        """(N_OWN, N_ABILITIES) bools."""
        return np.unpackbits(self.arrays["available"][t], axis=-1, count=N_ABILITIES).astype(bool)

    def commands(self, t: int) -> dict[str, np.ndarray]:
        """The step's commands in pack_commands layout."""
        a = self.arrays
        return {
            "ability": a["ability"][t],
            "units": np.unpackbits(a["units"][t], axis=-1, count=N_OWN_TOKENS).astype(bool),
            "target_kind": a["target_kind"][t],
            "target_token": a["target_token"][t],
            "cell": a["cell"][t],
            "sub": a["sub"][t],
            "queued": a["queued"][t],
        }


def iter_demos(root: Path | str, teacher: str | None = None, held_out: bool = False) -> Iterator[Path]:
    """Recorded games under root, oldest first; the held-out set or the ring."""
    root = Path(root)
    base = root / HELD_OUT_DIR if held_out else root
    pattern = f"{teacher}/*.npz" if teacher else "*/*.npz"
    files = [p for p in base.glob(pattern) if (held_out or p.parent.name != HELD_OUT_DIR)
             and not p.name.endswith(".tmp.npz")]
    yield from sorted(files, key=lambda p: p.stat().st_mtime)

