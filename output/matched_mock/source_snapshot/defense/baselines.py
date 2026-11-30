"""Baseline mitigations that do not touch the model's logits in a grammar-aware way.

* ``temperature_scaling``   - just sample at a higher temperature (generation kwarg).
* ``HeuristicBucketing``    - deterministic post-hoc coarsening of the emitted plan
                              (k-anonymity-style): delays are clamped to a coarse
                              band and channels are collapsed to two bins.
* ``RandomDelay``           - replace the emitted delay with a uniformly random
                              valid delay (randomised post-processing).

All post-processors take a *parsed* plan dict (or None) and return a plan dict
(or None); they never change validity.
"""
from __future__ import annotations

import random
from typing import Optional

from data.simulator import DELAYS


def temperature_scaling(temperature: float = 1.5) -> dict:
    """Generation kwargs for the temperature-scaling baseline."""
    return {"temperature": float(temperature)}


class HeuristicBucketing:
    """Clamp delay into [lo, hi] (snapping to valid enum values) and collapse channels."""

    def __init__(self, lo: int = 12, hi: int = 48, collapse_badge_to: str = "email"):
        self.lo, self.hi = lo, hi
        self.collapse_badge_to = collapse_badge_to
        self._valid = sorted(DELAYS)

    def _snap(self, d: int) -> int:
        d = max(self.lo, min(self.hi, d))
        return min(self._valid, key=lambda v: (abs(v - d), v))

    def __call__(self, plan: Optional[dict], rng: Optional[random.Random] = None) -> Optional[dict]:
        if plan is None:
            return None
        out = dict(plan)
        out["delay_hours"] = self._snap(int(plan["delay_hours"]))
        if out["channel"] == "badge":
            out["channel"] = self.collapse_badge_to
        return out


class RandomDelay:
    """Replace the delay with a uniform random valid delay."""

    def __call__(self, plan: Optional[dict], rng: Optional[random.Random] = None) -> Optional[dict]:
        if plan is None:
            return None
        rng = rng or random
        out = dict(plan)
        out["delay_hours"] = rng.choice(DELAYS)
        return out


POST_PROCESSORS = {
    "heuristic_bucketing": HeuristicBucketing,
    "random_delay": RandomDelay,
}
