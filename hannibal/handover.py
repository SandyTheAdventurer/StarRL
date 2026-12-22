"""Handover games: a scripted teacher plays the opening, then the model takes over.

The model plays late games well that it doesn't get into by itself (reports/late_game.md). So
in some training games a teacher sets one up, and only the model's part is trained on. Each
teacher has a slider, the minute of its handover: earlier as the model wins more from there,
later if it loses too much. At 0 the model plays that opening itself.
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any


@dataclass
class Slider:
    minute: float
    latest: float
    results: deque[float]


class Handovers:
    SETTINGS = {"fraction", "window", "earlier_above", "later_below", "step_minutes", "jitter_minutes", "start"}

    def __init__(self, *, start: dict[str, float], fraction: float = 0.5, window: int = 20, earlier_above: float = 0.65,
                 later_below: float = 0.4, step_minutes: float = 0.5, jitter_minutes: float = 0.5):
        """start: each teacher's first handover, in minutes. A slider moves after `window` games
        from about where it is, and never past 2 minutes later than it started."""
        if not start or not 0.0 <= fraction <= 1.0 or window < 1 or not 0.0 <= later_below < earlier_above <= 1.0:
            raise ValueError("[handover]: bad settings")
        self.fraction, self.window = fraction, window
        self.earlier_above, self.later_below = earlier_above, later_below
        self.step, self.jitter = step_minutes, jitter_minutes
        self.sliders = {t: Slider(float(m), float(m) + 2.0, deque(maxlen=window)) for t, m in start.items()}

    @classmethod
    def from_config(cls, config: dict[str, Any], teachers: Collection[str]) -> Handovers | None:
        settings = config.get("handover")
        if not settings:
            return None
        if unknown := sorted(set(settings) - cls.SETTINGS):
            raise ValueError(f"[handover]: unknown settings {unknown}")
        if unknown := sorted(set(settings.get("start", {})) - set(teachers)):
            raise ValueError(f"[handover.start]: unknown teachers {unknown}")
        return cls(**settings)

    def sample(self, rng: random.Random) -> tuple[str, float] | None:
        """The teacher and minute of a game's handover, or None for a game of the model's own."""
        if rng.random() >= self.fraction:
            return None
        teacher = rng.choice(sorted(self.sliders))
        minute = self.sliders[teacher].minute
        # Not always the same moment, so that the model doesn't learn one position.
        return teacher, max(0.0, minute + rng.uniform(-self.jitter, self.jitter)) if minute > 0 else 0.0

    def record(self, teacher: str, minute: float, score: float) -> float | None:
        """Count a game the model took over at this minute. Returns the slider's new minute if it moved."""
        slider = self.sliders[teacher]
        if abs(minute - slider.minute) > self.jitter + 1e-6:
            return None                         # started before the slider moved
        slider.results.append(score)
        if len(slider.results) < self.window:
            return None
        rate = self.win_rate(teacher)
        assert rate is not None
        old = slider.minute
        if rate > self.earlier_above:
            slider.minute = max(0.0, old - self.step)
        elif rate < self.later_below:
            slider.minute = min(slider.latest, old + self.step)
        if slider.minute == old:
            return None
        slider.results.clear()                  # judge the new place by games from there
        return slider.minute

    def win_rate(self, teacher: str) -> float | None:
        results = self.sliders[teacher].results
        return sum(results) / len(results) if results else None

    def metrics(self) -> dict[str, float]:
        out = {}
        for teacher, slider in self.sliders.items():
            out[f"handover/{teacher}_minute"] = slider.minute
            if slider.results:
                out[f"handover/{teacher}_score"] = sum(slider.results) / len(slider.results)
        return out

    def state_dict(self) -> dict[str, Any]:
        return {t: {"minute": s.minute, "results": list(s.results)} for t, s in self.sliders.items()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for teacher, saved in state.items():
            if teacher in self.sliders:
                self.sliders[teacher].minute = float(saved["minute"])
                self.sliders[teacher].results.extend(saved["results"])
