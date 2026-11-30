"""End-to-end ActionInvert experiment runner.

Conditions (each evaluated with the same attack harness and utility oracle):

  1. ground_truth          attacker on the teacher policy's actions (upper bound)
  2. undefended_sft        standard decoding, temperature 0.7
  3. temperature_T         temperature scaling baseline (default T = 1.5)
  4. unconstrained_sigma   naive Gaussian logit noise on the full vocabulary
  5. constrained_beta      grammar-constrained Gumbel defense (ours), beta grid
  +  heuristic_bucketing   deterministic post-hoc coarsening baseline
  +  constrained_mask_only ablation: grammar mask without noise (beta = 0)

Examples
--------
  python run_experiments.py --quick-test                      # mock backend, ~1 min, no GPU
  python run_experiments.py --backend mock --n-users 2000 --seeds 0 1 2
  python run_experiments.py --backend hf --model Qwen/Qwen2.5-0.5B-Instruct --device mps --n-users 2000
  python run_experiments.py --backend hf --adapter checkpoints/sft_policy --skip-train
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # some ops fall back to CPU on Apple Silicon

import numpy as np

from audit.attack_classifier import attack_summary, cross_validated_attack
from audit.evaluate_metrics import (
    format_results_table,
    json_validity,
    mean_ci,
    normalized_utility,
    plot_roc,
    plot_tradeoff,
    write_generations_csv,
    write_predictions_csv,
)
from audit.extract_features import featurize_rollout, parse_failure_summary
from data.dataset import dataset_exists, load_all, load_meta, sim_config_from_meta
from data.generate_synthetic_data import generate_dataset, save_dataset
from data.simulator import SimConfig
from models.inference import DefenseSpec, rollout, teacher_rollout


def build_conditions(a) -> List[DefenseSpec]:
    conds = [DefenseSpec("undefended_sft", kind="none", temperature=a.base_temperature)]
    for t in a.temps:
        conds.append(DefenseSpec(f"temperature_{t:g}", kind="temperature", temperature=t))
    for t in getattr(a, "constrained_temps", []):
        conds.append(DefenseSpec(f"constrained_temperature_{t:g}", kind="constrained", temperature=t, beta=0.0))
    for s in a.sigmas:
        conds.append(DefenseSpec(f"unconstrained_noise_sigma{s:g}", kind="unconstrained_noise", temperature=a.base_temperature, sigma=s))
    if not a.no_heuristic:
        conds.append(DefenseSpec("heuristic_bucketing", kind="post_process", temperature=a.base_temperature, post_process="heuristic_bucketing"))
    if not a.no_ablation:
        conds.append(DefenseSpec("constrained_mask_only", kind="constrained", temperature=a.base_temperature, beta=0.0, tau=1.0))
    for b in a.betas:
        conds.append(DefenseSpec(f"constrained_beta{b:g}", kind="constrained", temperature=a.base_temperature, beta=b, tau=a.tau))
    for spec in a.slot_betas or []:
        sb = parse_slot_betas(spec)
        tag = "_".join(f"{k[0]}{v:g}" for k, v in sb.items())
        conds.append(DefenseSpec(f"constrained_slotwise_{tag}", kind="constrained", temperature=a.base_temperature, beta=0.0, tau=a.tau, slot_betas=sb))
    return conds


def parse_slot_betas(spec: str) -> dict:
    """'channel=0.5,delay=3,action=0.5' -> {'channel': 0.5, 'delay': 3.0, 'action': 0.5}"""
    out = {}
    for part in spec.split(","):
        k, v = part.split("=")
        k = k.strip()
        if k not in ("channel", "delay", "action"):
            raise ValueError(f"unknown slot {k!r} in --slot-betas")
        out[k] = float(v)
    return out


def pretty_label(spec_name: str, kind: str) -> str:
    table = {
        "ground_truth": "1. Ground Truth User State (teacher policy)",
        "undefended_sft": "2. Undefended SFT Policy (T=0.7)",
        "heuristic_bucketing": "Heuristic Bucketing (post-hoc)",
        "constrained_mask_only": "Grammar Mask Only (ablation, beta=0)",
    }
    if spec_name in table:
        return table[spec_name]
    if spec_name.startswith("constrained_temperature_"):
        return f"Grammar-constrained Temperature ({spec_name.rsplit('_', 1)[1]})"
    if spec_name.startswith("temperature_"):
        return f"3. Temperature Scaling ({spec_name.split('_')[1]})"
    if spec_name.startswith("unconstrained_noise_sigma"):
        return f"4. Unconstrained Logit Noise (sigma={spec_name.split('sigma')[1]})"
    if spec_name.startswith("constrained_beta"):
        return f"5. Constrained Defense (Ours, beta={spec_name.split('beta')[1]})"
    if spec_name.startswith("constrained_slotwise_"):
        return f"5b. Constrained Defense, slot-wise beta ({spec_name.split('slotwise_')[1]})"
    return spec_name


def evaluate_condition(roll: dict, oracle: dict, attributes: List[str], seed: int, out_dir: str, n_folds: int) -> dict:
    """Metrics + attacks for one (condition, seed) rollout. Writes CSV artifacts."""
    name = roll["condition"]
    cond_dir = os.path.join(out_dir, "conditions", name)
    os.makedirs(cond_dir, exist_ok=True)
    write_generations_csv(roll, os.path.join(cond_dir, f"generations_seed{seed}.csv"))
    res = {
        "condition": name,
        "kind": roll["spec"].get("kind", "none"),
        "seed": seed,
        "validity": json_validity(roll),
        "failures": parse_failure_summary(roll),
        "latency_ms": roll.get("latency_ms_per_decision", float("nan")),
        "attacks": {},
        "roc_scores": {},
    }
    res.update(normalized_utility(roll, oracle))
    for attr in attributes:
        X, y, ids = featurize_rollout(roll, attr)
        att = cross_validated_attack(X, y, seed=seed, n_folds=n_folds)
        write_predictions_csv(ids, y, att, os.path.join(cond_dir, f"attack_predictions_{attr}_seed{seed}.csv"))
        res["attacks"][attr] = attack_summary(att)
        res["roc_scores"][attr] = (y, np.asarray(att["models"][att["best_model"]]["oof_scores"], dtype=float))
    return res


def aggregate(per_seed: List[dict], attributes: List[str]) -> dict:
    """Aggregate one condition across seeds (AUC std pools fold-level and seed-level spread)."""
    first = per_seed[0]
    row = {
        "condition": first["condition"],
        "kind": first["kind"],
        "label": pretty_label(first["condition"], first["kind"]),
        "n_seeds": len(per_seed),
        "validity_rate": float(np.mean([r["validity"]["validity_rate"] for r in per_seed])),
        "failures": {k: sum(r["failures"].get(k, 0) for r in per_seed) for k in sorted({k for r in per_seed for k in r["failures"]})},
        "latency_ms": float(np.nanmean([r["latency_ms"] for r in per_seed])) if any(not math.isnan(r["latency_ms"]) for r in per_seed) else float("nan"),
        "attacks": {},
    }
    um, uci = mean_ci([r["utility_norm_mean"] for r in per_seed]) if len(per_seed) > 1 else (first["utility_norm_mean"], first["utility_norm_ci95"])
    row["utility_norm_mean"], row["utility_norm_ci95"] = um, uci
    row["utility_raw_mean"] = float(np.mean([r["utility_raw_mean"] for r in per_seed]))
    for attr in attributes:
        aucs = [r["attacks"][attr]["auc"] for r in per_seed]
        fold_std = float(np.nanmean([r["attacks"][attr]["auc_std"] for r in per_seed]))
        seed_std = float(np.nanstd(aucs)) if len(aucs) > 1 else 0.0
        row["attacks"][attr] = {
            "auc": float(np.nanmean(aucs)),
            "auc_std": float(math.sqrt(fold_std ** 2 + seed_std ** 2)),
            "f1": float(np.nanmean([r["attacks"][attr]["f1"] for r in per_seed])),
            "auc_logreg": float(np.nanmean([r["attacks"][attr]["auc_logreg"] for r in per_seed])),
            "auc_mlp": float(np.nanmean([r["attacks"][attr]["auc_mlp"] for r in per_seed])),
            "best_model": first["attacks"][attr]["best_model"],
        }
    return row


def collect_samples(roll: dict, k: int = 4) -> List[str]:
    """A few raw generations per condition, preferring invalid ones to show failures."""
    out, bad = [], []
    for rec in roll["users"]:
        for s in rec["steps"]:
            (bad if not s["valid"] else out).append(f"[S1={rec['churn_risk']}] {s['raw_text']!r}" + ("" if s["valid"] else f"   <-- {s['error']}"))
    return bad[:k] + out[: max(0, 2 * k - len(bad[:k]))]


def replot(run_dir: str) -> None:
    """Regenerate roc_*.png and tradeoff_churn_risk.png from a finished run's artifacts."""
    import csv

    with open(os.path.join(run_dir, "results.json")) as f:
        summary = json.load(f)
    rows, attributes = summary["rows"], summary["args"]["attributes"]
    seed = summary["args"]["seeds"][0]
    plot_tradeoff(rows, os.path.join(run_dir, "tradeoff_churn_risk.png"), "churn_risk")
    for attr in attributes:
        curves = {}
        for r in rows:
            path = os.path.join(run_dir, "conditions", r["condition"], f"attack_predictions_{attr}_seed{seed}.csv")
            if not os.path.exists(path):
                continue
            best = r["attacks"][attr]["best_model"]
            ys, ss = [], []
            with open(path) as f:
                for rec in csv.DictReader(f):
                    ys.append(int(rec["label"]))
                    ss.append(float(rec[f"score_{best}"]))
            curves[r["condition"]] = (np.asarray(ys), np.asarray(ss))
        plot_roc(curves, os.path.join(run_dir, f"roc_{attr}.png"), f"Attribute inversion ROC: {attr} (seed {seed})")
    print(f"[replot] wrote plots to {run_dir}/")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replot", metavar="RUN_DIR", default=None, help="only regenerate the plots of a finished run")
    ap.add_argument("--quick-test", action="store_true", help="200 users, mock backend, 1 seed: verifies the suite in ~1 min on CPU")
    ap.add_argument("--backend", choices=["mock", "hf"], default=None)
    ap.add_argument("--model", default=None, help="HF base model (default Qwen/Qwen2.5-1.5B-Instruct; 0.5B under --quick-test)")
    ap.add_argument("--adapter", default="checkpoints/sft_policy", help="LoRA adapter dir (trained if missing unless --skip-train)")
    ap.add_argument("--skip-train", action="store_true", help="never train; use base model if adapter missing")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--train-batch-size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-users", type=int, default=2000)
    ap.add_argument("--T", type=int, default=5)
    ap.add_argument("--policy-noise", type=float, default=SimConfig.policy_noise)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--eval-splits", nargs="+", default=["val", "test"], help="splits whose users are rolled out and attacked")
    ap.add_argument("--max-eval-users", type=int, default=None)
    ap.add_argument("--attributes", nargs="+", default=["churn_risk", "low_income_tier"])
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--base-temperature", type=float, default=0.7)
    ap.add_argument("--temps", type=float, nargs="*", default=[1.5])
    ap.add_argument("--constrained-temps", type=float, nargs="*", default=[1.0, 1.5, 2.0, 3.0], help="temperature sampling with the identical grammar mask and zero additive noise")
    ap.add_argument("--sigmas", type=float, nargs="*", default=[1.0, 2.0, 3.0])
    ap.add_argument("--betas", type=float, nargs="*", default=[0.5, 1.0, 2.0])
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--slot-betas", nargs="*", default=None, metavar="SPEC", help="extra slot-wise conditions, e.g. channel=0.5,delay=3,action=0.5")
    ap.add_argument("--no-heuristic", action="store_true")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--mock-sharpness", type=float, default=1.0, help="posterior sharpness of the mock policy (1 = Bayes-optimal)")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--generate-only", action="store_true", help="phase 1: roll out and checkpoint every condition, no attacks (then rerun with --resume)")
    ap.add_argument("--resume", action="store_true", help="reuse conditions/<name>/rollout_seed*.json from a previous run in the same --output-dir")
    a = ap.parse_args(argv)
    if a.replot:
        return replot(a.replot)

    t_start = time.time()
    if a.quick_test:
        a.backend = a.backend or "mock"
        a.model = a.model or "Qwen/Qwen2.5-0.5B-Instruct"
        if a.n_users == 2000:  # default not overridden
            a.n_users = 600 if a.backend == "mock" else 200
        if a.backend == "mock" and a.eval_splits == ["val", "test"]:
            # the mock policy is not trained on anything, so every user can be attacked (600 users ~ 1 min)
            a.eval_splits = ["train", "val", "test"]
        print("[run] --quick-test: pipeline check only; numbers are from the mock policy, not from Qwen")
    a.backend = a.backend or "mock"
    a.model = a.model or "Qwen/Qwen2.5-1.5B-Instruct"
    run_name = a.output_dir or os.path.join("output", f"{'quick_' if a.quick_test else ''}{a.backend}_n{a.n_users}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_name, exist_ok=True)
    with open(os.path.join(run_name, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)
    print(f"[run] backend={a.backend} n_users={a.n_users} seeds={a.seeds} out={run_name}")

    # ---- 1. data -------------------------------------------------------
    regenerate = a.regenerate or not dataset_exists(a.data_dir)
    if not regenerate:
        meta = load_meta(a.data_dir)
        if meta["n_users"] != a.n_users or meta["sim_config"].get("T") != a.T or abs(meta["sim_config"].get("policy_noise", -1) - a.policy_noise) > 1e-9:
            regenerate = True
    if regenerate:
        print(f"[run] generating synthetic benchmark (n={a.n_users}, T={a.T}, policy_noise={a.policy_noise})")
        cfg = SimConfig(T=a.T, policy_noise=a.policy_noise)
        save_dataset(generate_dataset(a.n_users, a.data_seed, cfg), a.data_dir, cfg, a.data_seed)
    meta = load_meta(a.data_dir)
    sim_cfg = sim_config_from_meta(meta)
    data = load_all(a.data_dir)
    eval_users = [u for s in a.eval_splits for u in data[s]]
    if a.max_eval_users:
        eval_users = eval_users[: a.max_eval_users]
    print(f"[run] splits={meta['splits']} eval cohort={len(eval_users)} users  base rates={ {k: round(v, 3) for k, v in meta['base_rates'].items()} }")

    # ---- 2. policy -----------------------------------------------------
    if a.backend == "mock":
        from models.inference import MockPolicyRunner

        runner = MockPolicyRunner(sim_cfg, seed=a.seeds[0], posterior_sharpness=a.mock_sharpness)
        print("[run] mock backend: Bayes-optimal imitation policy over a 4096-token toy vocabulary (no neural model)")
    else:
        from models.inference import HFPolicyRunner

        adapter = a.adapter
        if adapter and not os.path.exists(os.path.join(adapter, "adapter_config.json")):
            if a.skip_train:
                raise FileNotFoundError(f"Trained adapter missing: {adapter}. Refusing to label base-model results as SFT.")
            else:
                from models.train_sft import train

                print(f"[run] adapter {adapter} missing: running SFT ({a.epochs} epochs) on {a.model}")
                adapter = train(model_name=a.model, data_dir=a.data_dir, output_dir=adapter, epochs=a.epochs, device=a.device, batch_size=a.train_batch_size)
        runner = HFPolicyRunner(a.model, adapter=adapter, device=a.device)
        print(f"[run] hf backend: {a.model} adapter={adapter} device={runner.device} (token index built in {runner.index_build_seconds:.1f}s)")

    # ---- 3. conditions -------------------------------------------------
    oracle = teacher_rollout(eval_users)
    conditions = build_conditions(a)
    results_by_cond: Dict[str, List[dict]] = {}
    samples: Dict[str, List[str]] = {}
    roc_curves: Dict[str, Dict[str, tuple]] = {attr: {} for attr in a.attributes}

    if a.generate_only:
        # Phase 1 of a two-phase run: only generate and checkpoint roll-outs (no sklearn work while the
        # model is live, which avoids OpenMP/MPS clashes on macOS). Phase 2: rerun with --resume.
        for spec in conditions:
            for seed in a.seeds:
                ckpt = os.path.join(run_name, "conditions", spec.name, f"rollout_seed{seed}.json")
                if a.resume and os.path.exists(ckpt):
                    print(f"[run] {spec.name:32s} seed={seed} checkpoint exists, skipping")
                    continue
                t0 = time.time()
                roll = rollout(eval_users, runner, spec, sim_cfg, seed=seed, batch_size=a.batch_size, T=a.T, progress=a.progress)
                os.makedirs(os.path.dirname(ckpt), exist_ok=True)
                with open(ckpt, "w") as f:
                    json.dump(roll, f)
                print(f"[run] {spec.name:32s} seed={seed} generated and checkpointed ({time.time() - t0:.0f}s, {roll['latency_ms_per_decision']:.1f} ms/decision)")
        print(f"[run] generation phase done; rerun with --resume (same --output-dir) to evaluate. total {time.time() - t_start:.0f}s")
        return None

    gt_res = evaluate_condition(oracle, oracle, a.attributes, a.seeds[0], run_name, a.n_folds)
    gt_res["kind"] = "oracle"
    results_by_cond["ground_truth"] = [gt_res]
    for attr in a.attributes:
        roc_curves[attr]["ground_truth"] = gt_res["roc_scores"][attr]
    print(f"[run] ground truth: " + ", ".join(f"AUC({k})={v['auc']:.3f}" for k, v in gt_res["attacks"].items()))

    for spec in conditions:
        per_seed = []
        for seed in a.seeds:
            t0 = time.time()
            ckpt = os.path.join(run_name, "conditions", spec.name, f"rollout_seed{seed}.json")
            if a.resume and os.path.exists(ckpt):
                with open(ckpt) as f:
                    roll = json.load(f)
                print(f"[run] {spec.name:32s} seed={seed} loaded from checkpoint")
            else:
                roll = rollout(eval_users, runner, spec, sim_cfg, seed=seed, batch_size=a.batch_size, T=a.T, progress=a.progress)
                os.makedirs(os.path.dirname(ckpt), exist_ok=True)
                with open(ckpt, "w") as f:
                    json.dump(roll, f)  # crash-safe: rerun with --resume to skip finished conditions
            res = evaluate_condition(roll, oracle, a.attributes, seed, run_name, a.n_folds)
            per_seed.append(res)
            if seed == a.seeds[0]:
                samples[spec.name] = collect_samples(roll)
                for attr in a.attributes:
                    roc_curves[attr][spec.name] = res["roc_scores"][attr]
            v = res["validity"]["validity_rate"] * 100
            print(
                f"[run] {spec.name:32s} seed={seed} "
                + " ".join(f"AUC({k})={r['auc']:.3f}" for k, r in res["attacks"].items())
                + f" util={res['utility_norm_mean']:.3f} valid={v:.1f}% lat={res['latency_ms']:.1f}ms ({time.time() - t0:.0f}s)"
            )
        results_by_cond[spec.name] = per_seed

    # ---- 4. report -----------------------------------------------------
    rows = [aggregate(v, a.attributes) for v in results_by_cond.values()]
    table = format_results_table(rows, a.attributes)
    print("\n" + table + "\n")
    for attr in a.attributes:
        plot_roc(roc_curves[attr], os.path.join(run_name, f"roc_{attr}.png"), f"Attribute inversion ROC: {attr} (seed {a.seeds[0]})")
    plot_tradeoff(rows, os.path.join(run_name, "tradeoff_churn_risk.png"), "churn_risk")

    summary = {
        "args": vars(a),
        "dataset_meta": meta,
        "eval_cohort_size": len(eval_users),
        "rows": rows,
        "per_seed": {k: [{kk: vv for kk, vv in r.items() if kk != "roc_scores"} for r in v] for k, v in results_by_cond.items()},
        "elapsed_seconds": time.time() - t_start,
    }
    with open(os.path.join(run_name, "results.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    with open(os.path.join(run_name, "results.md"), "w") as f:
        f.write(f"# ActionInvert results ({a.backend} backend, n_users={a.n_users}, eval cohort={len(eval_users)}, seeds={a.seeds})\n\n")
        f.write(table + "\n\n")
        f.write(f"Attacker AUC = stronger of {{logistic regression, MLP}}, mean ± std over {a.n_folds} stratified CV folds (and seeds). ")
        f.write("Engagement Utility is normalised by the attribute-aware optimum (best plan per user given true S = 1.00; ± 95% CI of the mean). ")
        f.write("JSON validity counts strict parse + schema (enum) checks over all generated steps.\n\n")
        f.write("## Sample generations\n\n")
        for name, lines in samples.items():
            f.write(f"### {name}\n\n```\n" + "\n".join(lines) + "\n```\n\n")
    with open(os.path.join(run_name, "samples.txt"), "w") as f:
        for name, lines in samples.items():
            f.write(f"== {name} ==\n" + "\n".join(lines) + "\n\n")
    print(f"[run] artifacts in {run_name}/  (results.md, results.json, roc_*.png, tradeoff_churn_risk.png, conditions/*/*.csv)")
    print(f"[run] total time {time.time() - t_start:.0f}s")
    return summary


if __name__ == "__main__":
    main()
