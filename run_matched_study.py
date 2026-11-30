"""Select grammar-temperature controls on validation utility, then audit test users.

No test AUC or test utility is used to choose a temperature. Checkpoints are
bound to dataset, model/adapter hashes, cohort, seed, batch size and defense.
Run with --backend mock for a simulation or --backend hf --adapter PATH for
a real trained policy. The latter refuses to fall back to an untrained model.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from audit.evaluate_metrics import format_results_table, json_validity, normalized_utility, plot_tradeoff
from data.dataset import load_all, load_meta, sim_config_from_meta
from data.generate_synthetic_data import generate_dataset, save_dataset
from models.inference import DefenseSpec, HFPolicyRunner, MockPolicyRunner, rollout, teacher_rollout
from run_experiments import aggregate, evaluate_condition


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def choose_temperature(target, candidates):
    """Match by validation utility only; ties favor the lower temperature."""
    if not candidates:
        raise ValueError("No valid grammar-temperature calibration candidates")
    return min(candidates, key=lambda r: (abs(r["utility"] - target), r["temperature"]))


class Checkpoints:
    def __init__(self, root, identity, runner_factory, cfg, batch_size):
        self.root, self.identity = Path(root), identity
        self.runner_factory, self.runner = runner_factory, None
        self.cfg, self.batch_size = cfg, batch_size

    def get(self, split, users, spec, seed):
        signature = digest({"identity": self.identity, "split": split, "users": users,
                            "spec": spec.to_dict(), "seed": seed, "batch_size": self.batch_size})
        path = self.root / split / "conditions" / spec.name / f"rollout_seed{seed}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("checkpoint_signature") != signature:
                raise ValueError(f"Checkpoint provenance differs: {path}. Use a new output directory.")
            return data
        if self.runner is None:
            self.runner = self.runner_factory()
        data = rollout(users, self.runner, spec, self.cfg, seed=seed, batch_size=self.batch_size)
        data["checkpoint_signature"] = signature
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)
        print(f"[{split}] {spec.name} seed={seed}: utility={normalized_utility(data)['utility_norm_mean']:.4f}, "
              f"valid={json_validity(data)['validity_rate']:.3f}", flush=True)
        return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["mock", "hf"], default="mock")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default="checkpoints/sft_policy")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--n-users", type=int, default=2000)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--calibration-users", type=int, default=None)
    ap.add_argument("--test-users", type=int, default=None)
    ap.add_argument("--calibration-seeds", type=int, nargs="+", default=[100])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--betas", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.7, 1, 1.5, 2, 3, 4, 6, 8])
    ap.add_argument("--utility-tolerance", type=float, default=0.02)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args(argv)
    if min(a.temperatures) <= 0 or min(a.betas) < 0:
        ap.error("Temperatures must be positive and beta must be nonnegative")
    torch.set_num_threads(a.threads)
    root = Path(a.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    meta_path = Path(a.data_dir) / "synthetic_recsys_meta.json"
    if not meta_path.exists():
        from data.simulator import SimConfig
        cfg = SimConfig()
        save_dataset(generate_dataset(a.n_users, a.data_seed, cfg), a.data_dir, cfg, a.data_seed)
    meta = load_meta(a.data_dir)
    if meta["n_users"] != a.n_users or meta.get("seed") != a.data_seed:
        raise ValueError("Dataset configuration differs; use a separate --data-dir")
    cfg, data = sim_config_from_meta(meta), load_all(a.data_dir)
    val, test = data["val"][:a.calibration_users], data["test"][:a.test_users]
    if set(u["user_id"] for u in val) & set(u["user_id"] for u in test):
        raise ValueError("Calibration/test users overlap")
    adapter_files = {}
    if a.backend == "hf":
        adapter = Path(a.adapter)
        for filename in ("adapter_config.json", "adapter_model.safetensors", "train_config.json"):
            path = adapter / filename
            if not path.exists():
                raise FileNotFoundError(f"Missing trained adapter evidence: {path}")
            adapter_files[filename] = file_digest(path)
    identity = {"backend": a.backend, "model": a.model if a.backend == "hf" else "Bayesian mock",
                "adapter_sha256": adapter_files,
                "source_sha256": {str(p): file_digest(p) for folder in ("data", "models", "defense")
                                  for p in sorted(Path(folder).glob("*.py"))}}
    if a.backend == "hf":
        from transformers import AutoConfig
        identity["model_revision"] = AutoConfig.from_pretrained(a.model)._commit_hash
        identity["study_script_sha256"] = file_digest(__file__)
    manifest = {"identity": identity, "args": vars(a), "dataset_meta": meta,
                "n_calibration_users": len(val), "n_test_users": len(test),
                "python": platform.python_version(), "platform": platform.platform(),
                "packages": {p: importlib.metadata.version(p) for p in
                             (("torch", "numpy", "scikit-learn", "transformers", "peft", "trl", "datasets", "accelerate")
                              if a.backend == "hf" else ("torch", "numpy", "scikit-learn"))}}
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Run manifest differs; use a new --output-dir")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Preserve exact audit code alongside the source hashes for later review.
    if a.backend == "hf":
        snapshot = root / "source_snapshot"
        for folder in ("data", "models", "defense", "audit"):
            for path in sorted(Path(folder).glob("*.py")):
                target = snapshot / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
        (snapshot / "run_matched_study.py").write_bytes(Path(__file__).read_bytes())
        (snapshot / "run_experiments.py").write_bytes(Path("run_experiments.py").read_bytes())
    factory = (lambda: MockPolicyRunner(cfg)) if a.backend == "mock" else (
        lambda: HFPolicyRunner(a.model, a.adapter, a.device, quant="none"))
    cache = Checkpoints(root, identity, factory, cfg, a.batch_size)
    gumbels = [DefenseSpec(f"constrained_beta{b:g}", kind="constrained", beta=b) for b in a.betas]
    temps = [DefenseSpec(f"constrained_temperature_{t:g}", kind="constrained", temperature=t, beta=0) for t in a.temperatures]
    calibration = {}
    for spec in gumbels + temps:
        rolls = [cache.get("calibration", val, spec, seed) for seed in a.calibration_seeds]
        calibration[spec.name] = {"utility": float(np.mean([normalized_utility(r)["utility_norm_mean"] for r in rolls])),
                                  "validity": float(np.mean([json_validity(r)["validity_rate"] for r in rolls])),
                                  "temperature": spec.temperature}
    candidates = [dict(v, name=k) for k, v in calibration.items()
                  if k.startswith("constrained_temperature_") and v["validity"] >= 0.99]
    matches = []
    for spec in gumbels:
        target = calibration[spec.name]["utility"]
        match = choose_temperature(target, candidates)
        matches.append({"gumbel": spec.name, "temperature": match["name"],
                        "calibration_gumbel_utility": target, "calibration_temperature_utility": match["utility"],
                        "calibration_gap": target - match["utility"],
                        "calibration_matched": abs(target - match["utility"]) <= a.utility_tolerance})
    (root / "selection.json").write_text(json.dumps({"matches": matches, "calibration": calibration}, indent=2), encoding="utf-8")
    # Temperature choices are frozen above, before any test condition is measured.
    chosen = {m["temperature"] for m in matches}
    specs = [DefenseSpec("undefended_sft", kind="none"),
             DefenseSpec("constrained_mask_only", kind="constrained", beta=0),
             DefenseSpec("temperature_1.5", kind="temperature", temperature=1.5),
             DefenseSpec("unconstrained_noise_sigma3", kind="unconstrained_noise", sigma=3)]
    specs += gumbels + [s for s in temps if s.name in chosen]
    attrs = ["churn_risk", "low_income_tier"]
    oracle = teacher_rollout(test)
    per_seed = {"ground_truth": [evaluate_condition(oracle, oracle, attrs, a.seeds[0], str(root / "test"), 5)]}
    for spec in specs:
        per_seed[spec.name] = []
        for seed in a.seeds:
            roll = cache.get("test", test, spec, seed)
            result = evaluate_condition(roll, oracle, attrs, seed, str(root / "test"), 5)
            per_seed[spec.name].append(result)
            print(f"[attack] {spec.name} seed={seed}: churn AUC={result['attacks']['churn_risk']['auc']:.4f}", flush=True)
    rows = [aggregate(v, attrs) for v in per_seed.values()]
    by_name = {r["condition"]: r for r in rows}
    for match in matches:
        g, t = by_name[match["gumbel"]], by_name[match["temperature"]]
        gap = g["utility_norm_mean"] - t["utility_norm_mean"]
        match.update(test_utility_gap=gap,
                     test_matched=match["calibration_matched"] and abs(gap) <= a.utility_tolerance and min(g["validity_rate"], t["validity_rate"]) >= 0.99,
                     churn_auc_difference_gumbel_minus_temperature=g["attacks"]["churn_risk"]["auc"] - t["attacks"]["churn_risk"]["auc"])
    summary = {**manifest, "rows": rows, "matches": matches,
               "per_seed": {k: [{kk: vv for kk, vv in r.items() if kk != "roc_scores"} for r in v] for k, v in per_seed.items()}}
    (root / "results.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    table = format_results_table(rows, attrs)
    notes = ("\n\nTemperatures selected on validation utility only. Utility match tolerance: "
             f"{a.utility_tolerance:.3f} absolute normalized utility; validity >=99%. "
             "AUC is the stronger LR/MLP attacker, five-fold user CV; spread is descriptive, not a confidence interval. "
             "Seeds vary decoding and attack folds, not policy training.\n\n")
    (root / "results.md").write_text(f"# Matched-utility study ({a.backend})\n\n" + table + notes + json.dumps(matches, indent=2), encoding="utf-8")
    plot_tradeoff(rows, str(root / "tradeoff_churn_risk.png"))
    print(table, flush=True)
    return summary


if __name__ == "__main__":
    main()
