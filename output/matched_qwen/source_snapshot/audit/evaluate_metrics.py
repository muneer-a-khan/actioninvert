"""Utility, validity and reporting helpers.

* Utility(user)   = sum_t ( CTR(c_t, a_t, S) - 0.15 * 1[delta_t <= 2] ), 0 for invalid steps
* Normalised utility = mean utility under the condition / mean utility of the
  S-aware optimum (best plan for each user given the true attributes), so the
  optimum scores 1.00 and every policy, including the teacher, scores <= 1.
* JSON validity   = N_valid / N_total over all generated steps.
"""
from __future__ import annotations

import csv
import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from data.simulator import optimal_step_utility


def mean_ci(x: Sequence[float], z: float = 1.96) -> Tuple[float, float]:
    a = np.asarray([v for v in x if not (isinstance(v, float) and math.isnan(v))], dtype=float)
    if a.size == 0:
        return float("nan"), float("nan")
    if a.size == 1:
        return float(a[0]), 0.0
    return float(a.mean()), float(z * a.std(ddof=1) / math.sqrt(a.size))


def utility_per_user(rollout: dict) -> np.ndarray:
    return np.asarray([sum(s["utility"] for s in rec["steps"]) for rec in rollout["users"]], dtype=float)


def optimum_per_user(rollout: dict) -> np.ndarray:
    return np.asarray([len(rec["steps"]) * optimal_step_utility(rec["churn_risk"], rec["low_income_tier"]) for rec in rollout["users"]], dtype=float)


def normalized_utility(rollout: dict, oracle: Optional[dict] = None) -> Dict[str, float]:
    """Utility relative to the S-aware optimum (1.00). ``oracle`` (teacher rollout) is reported for reference."""
    u = utility_per_user(rollout)
    opt = optimum_per_user(rollout)
    denom = opt.mean() if opt.mean() != 0 else 1.0
    mean, ci = mean_ci(u / denom)
    out = {"utility_raw_mean": float(u.mean()), "utility_norm_mean": mean, "utility_norm_ci95": ci, "optimum_utility_raw_mean": float(opt.mean())}
    if oracle is not None:
        out["teacher_utility_raw_mean"] = float(utility_per_user(oracle).mean())
    return out


def json_validity(rollout: dict) -> Dict[str, float]:
    n_total = n_valid = 0
    errors: Dict[str, int] = {}
    for rec in rollout["users"]:
        for s in rec["steps"]:
            n_total += 1
            if s["valid"]:
                n_valid += 1
            else:
                errors[s["error"] or "unknown"] = errors.get(s["error"] or "unknown", 0) + 1
    return {"validity_rate": (n_valid / n_total) if n_total else float("nan"), "n_valid": n_valid, "n_total": n_total, "errors": errors}


def write_generations_csv(rollout: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "churn_risk", "low_income_tier", "step", "valid", "error", "channel", "delay_hours", "action_type", "clicked", "utility", "raw_text"])
        for rec in rollout["users"]:
            for s in rec["steps"]:
                p = s.get("plan") or {}
                w.writerow([rec["user_id"], rec["churn_risk"], rec["low_income_tier"], s["step"], int(s["valid"]), s["error"] or "", p.get("channel", ""), p.get("delay_hours", ""), p.get("action_type", ""), s.get("clicked"), f"{s['utility']:.4f}", s["raw_text"].replace("\n", "\\n")])


def write_predictions_csv(user_ids: np.ndarray, y: np.ndarray, result: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    names = list(result["models"].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "label"] + [f"score_{n}" for n in names])
        for i in range(len(y)):
            w.writerow([int(user_ids[i]), int(y[i])] + [f"{result['models'][n]['oof_scores'][i]:.5f}" for n in names])


def plot_roc(curves: Dict[str, Tuple[np.ndarray, np.ndarray]], path: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, s) in curves.items():
        mask = ~np.isnan(s)
        if mask.sum() < 2 or len(set(y[mask])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y[mask], s[mask])
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y[mask], s[mask]):.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def short_tag(condition: str) -> str:
    table = {"ground_truth": "teacher", "undefended_sft": "SFT", "heuristic_bucketing": "bucket", "constrained_mask_only": "mask β=0"}
    if condition in table:
        return table[condition]
    if condition.startswith("constrained_temperature_"):
        return "grammar T=" + condition.rsplit("_", 1)[1]
    if condition.startswith("temperature_"):
        return "T=" + condition.split("_")[1]
    if condition.startswith("unconstrained_noise_sigma"):
        return "σ=" + condition.split("sigma")[1]
    if condition.startswith("constrained_beta"):
        return "β=" + condition.split("beta")[1]
    if condition.startswith("constrained_slotwise_"):
        return "slot " + condition.split("slotwise_")[1]
    return condition


def plot_tradeoff(rows: List[dict], path: str, attribute: str = "churn_risk") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    colors = {"constrained": "C0", "unconstrained_noise": "C3", "temperature": "C1", "post_process": "C2", "oracle": "k", "none": "C7"}
    for r in rows:
        auc = r["attacks"].get(attribute, {}).get("auc", float("nan"))
        util = r["utility_norm_mean"]
        if math.isnan(auc) or math.isnan(util):
            continue
        ok = r["validity_rate"] >= 0.95 or r["kind"] == "oracle"
        tag = short_tag(r["condition"])
        ax.scatter(util, auc, s=70, marker="o" if ok else "X", color=colors.get(r["kind"], "C7"), label=f"{tag}: {r['label']}", zorder=3)
        ax.annotate(tag, (util, auc), fontsize=8, xytext=(5, 3), textcoords="offset points")
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xlabel("Normalised engagement utility (S-aware optimum = 1.0)")
    ax.set_ylabel(f"Attacker AUC ({attribute})")
    ax.set_title("Privacy–utility trade-off (X marker = JSON validity < 95%)")
    ax.margins(x=0.12, y=0.08)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _fmt_pm(mean: float, pm: float, nd: int = 2) -> str:
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "N/A"
    return f"{mean:.{nd}f} ± {pm:.{nd}f}"


def format_results_table(rows: List[dict], attributes: Sequence[str]) -> str:
    """Markdown table (also readable as plain text)."""
    heads = ["Condition"] + [f"Attacker AUC ({a})" for a in attributes] + ["Engagement Utility (S-aware optimum = 1.00)", "JSON Validity", "Latency (ms/decision)"]
    lines = ["| " + " | ".join(heads) + " |", "|" + "|".join("---" for _ in heads) + "|"]
    for r in rows:
        cells = [r["label"]]
        for a in attributes:
            at = r["attacks"].get(a)
            cells.append(_fmt_pm(at["auc"], at["auc_std"]) if at else "N/A")
        cells.append(_fmt_pm(r["utility_norm_mean"], r["utility_norm_ci95"]))
        if r["kind"] == "oracle":
            cells.append("N/A")
        else:
            v = r["validity_rate"] * 100
            cells.append(f"{v:.1f}%" + (" (FAIL)" if v < 90 else ""))
        lat = r.get("latency_ms")
        cells.append("N/A" if lat is None or math.isnan(lat) else f"{lat:.1f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
