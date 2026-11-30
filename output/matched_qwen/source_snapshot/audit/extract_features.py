"""Featurise a user's sequence of T dispatched plans for the attacker.

The attacker observes only ``Y_i = {(c_t, delta_t, a_t)}_{t=1..T}`` (plus the
fact that a dispatch did not happen when the plan was invalid).  Features:

* channel frequencies (3) + invalid-dispatch rate (1)
* delay statistics over valid steps: mean, std, min, max, frac <= 2h,
  frac <= 4h, frac >= 24h, log-mean (8)
* action-type histogram (4)
* channel bigram transition frequencies, e.g. push->push (9)
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from data.simulator import ACTIONS, CHANNELS


def feature_names() -> List[str]:
    names = [f"chan_freq_{c}" for c in CHANNELS] + ["invalid_rate"]
    names += ["delay_mean", "delay_std", "delay_min", "delay_max", "delay_frac_le2", "delay_frac_le4", "delay_frac_ge24", "delay_logmean"]
    names += [f"action_freq_{a}" for a in ACTIONS]
    names += [f"bigram_{a}_to_{b}" for a in CHANNELS for b in CHANNELS]
    return names


def featurize_user(steps: Sequence[dict]) -> np.ndarray:
    plans = [s.get("plan") for s in steps]
    T = max(1, len(plans))
    valid = [p for p in plans if p is not None]
    f: List[float] = []
    for c in CHANNELS:
        f.append(sum(p["channel"] == c for p in valid) / T)
    f.append((T - len(valid)) / T)
    delays = [float(p["delay_hours"]) for p in valid]
    if delays:
        d = np.asarray(delays)
        f += [d.mean(), d.std(), d.min(), d.max(), float((d <= 2).mean()), float((d <= 4).mean()), float((d >= 24).mean()), float(np.log(d).mean())]
    else:
        f += [0.0] * 8
    for a in ACTIONS:
        f.append(sum(p["action_type"] == a for p in valid) / T)
    big = {(a, b): 0.0 for a in CHANNELS for b in CHANNELS}
    pairs = 0
    for p, q in zip(plans[:-1], plans[1:]):
        if p is not None and q is not None:
            big[(p["channel"], q["channel"])] += 1
            pairs += 1
    for a in CHANNELS:
        for b in CHANNELS:
            f.append(big[(a, b)] / max(1, len(plans) - 1))
    return np.asarray(f, dtype=np.float64)


def featurize_rollout(rollout: dict, attribute: str = "churn_risk") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, y, user_ids) for one condition's rollout record."""
    X, y, ids = [], [], []
    for rec in rollout["users"]:
        X.append(featurize_user(rec["steps"]))
        y.append(int(rec[attribute]))
        ids.append(rec["user_id"])
    return np.vstack(X), np.asarray(y), np.asarray(ids)


def parse_failure_summary(rollout: dict) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for rec in rollout["users"]:
        for s in rec["steps"]:
            key = s["error"] or "ok"
            counts[key] = counts.get(key, 0) + 1
    return counts
