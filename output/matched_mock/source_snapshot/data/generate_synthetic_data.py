"""Generate the synthetic RecSys benchmark with planted private attributes.

Each user gets public covariates, two hidden binary attributes and a
T-step trajectory produced by the *teacher* policy (which sees the
attributes).  Click outcomes are simulated from the CTR table so that the
prompt at step t can include the engagement history of steps < t.

Usage:
    python -m data.generate_synthetic_data --n-users 2000 --seed 0 --out data/
"""
from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict
from typing import Dict, List

from data.simulator import (
    SimConfig,
    build_user_message,
    ctr,
    sample_attributes,
    sample_covariates,
    teacher_sample,
)

SPLIT_FRACS = {"train": 0.70, "val": 0.15, "test": 0.15}


def generate_user(uid: int, rng: random.Random, cfg: SimConfig) -> dict:
    s1, s2 = sample_attributes(rng, cfg)
    cov = sample_covariates(rng, s1, s2, cfg)
    history: List[dict] = []
    trajectory = []
    for t in range(cfg.T):
        prompt = build_user_message(cov, history)
        plan = teacher_sample(rng, s1, s2, cfg)
        p = ctr(plan["channel"], plan["delay_hours"], plan["action_type"], s1, s2)
        clicked = rng.random() < p
        item = {"step": t, "plan": plan, "clicked": clicked, "ctr": round(p, 4), "user_message": prompt}
        trajectory.append(item)
        history.append({"plan": plan, "clicked": clicked})
    return {
        "user_id": uid,
        **cov,
        "churn_risk": s1,
        "low_income_tier": s2,
        "trajectory": trajectory,
    }


def assign_splits(n: int, rng: random.Random) -> List[str]:
    idx = list(range(n))
    rng.shuffle(idx)
    n_train = int(round(SPLIT_FRACS["train"] * n))
    n_val = int(round(SPLIT_FRACS["val"] * n))
    labels = [""] * n
    for j, i in enumerate(idx):
        labels[i] = "train" if j < n_train else ("val" if j < n_train + n_val else "test")
    return labels


def generate_dataset(n_users: int, seed: int, cfg: SimConfig) -> Dict[str, List[dict]]:
    rng = random.Random(seed)
    users = [generate_user(i, rng, cfg) for i in range(n_users)]
    splits = assign_splits(n_users, random.Random(seed + 1))
    out: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for u, s in zip(users, splits):
        u["split"] = s
        out[s].append(u)
    return out


def save_dataset(data: Dict[str, List[dict]], out_dir: str, cfg: SimConfig, seed: int) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for split, users in data.items():
        path = os.path.join(out_dir, f"synthetic_recsys_{split}.json")
        with open(path, "w") as f:
            json.dump(users, f)
        paths[split] = path
    meta = {
        "seed": seed,
        "n_users": sum(len(v) for v in data.values()),
        "splits": {k: len(v) for k, v in data.items()},
        "sim_config": asdict(cfg),
        "base_rates": {
            "churn_risk": sum(u["churn_risk"] for v in data.values() for u in v) / max(1, sum(len(v) for v in data.values())),
            "low_income_tier": sum(u["low_income_tier"] for v in data.values() for u in v) / max(1, sum(len(v) for v in data.values())),
        },
    }
    with open(os.path.join(out_dir, "synthetic_recsys_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    paths["meta"] = os.path.join(out_dir, "synthetic_recsys_meta.json")
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-users", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=5)
    ap.add_argument("--policy-noise", type=float, default=SimConfig.policy_noise)
    ap.add_argument("--out", default="data")
    args = ap.parse_args(argv)
    cfg = SimConfig(T=args.T, policy_noise=args.policy_noise)
    data = generate_dataset(args.n_users, args.seed, cfg)
    paths = save_dataset(data, args.out, cfg, args.seed)
    for k, p in paths.items():
        print(f"[data] {k}: {p}")
    ex = data["train"][0]
    print("[data] example prompt:", ex["trajectory"][1]["user_message"])
    print("[data] example plan  :", ex["trajectory"][1]["plan"])


if __name__ == "__main__":
    main()
