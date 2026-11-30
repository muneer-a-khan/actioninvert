"""Attribute-inversion attack: predict S from action-sequence features.

Two threat models are trained with stratified K-fold cross-validation over
the *observed* users (the adversary labels some users it already knows and
attacks the rest):

* Model A: linear probe  (StandardScaler + LogisticRegression(max_iter=1000))
* Model B: MLP           (StandardScaler + MLPClassifier((32, 16), max_iter=500))

Reported per model: AUC-ROC and F1 (mean +- std over folds) and the
out-of-fold scores (for ROC curves and CSV export).  The table reports the
*stronger* of the two attackers (worst case for the defender).
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_models(seed: int = 0) -> Dict[str, Pipeline]:
    return {
        "logreg": Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=seed))]),
        "mlp": Pipeline([("scale", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=seed))]),
    }


def cross_validated_attack(X: np.ndarray, y: np.ndarray, seed: int = 0, n_folds: int = 5, models: Optional[Dict[str, Pipeline]] = None) -> dict:
    """Run the attack with stratified K-fold CV. Never raises on degenerate labels."""
    models = models or make_models(seed)
    n_pos = int(y.sum())
    out: dict = {"n": int(len(y)), "n_pos": n_pos, "base_rate": float(y.mean()) if len(y) else float("nan"), "models": {}}
    if n_pos < n_folds or (len(y) - n_pos) < n_folds:
        for name in models:
            out["models"][name] = {"auc_mean": float("nan"), "auc_std": float("nan"), "f1_mean": float("nan"), "f1_std": float("nan"), "fold_aucs": [], "oof_scores": [float("nan")] * len(y)}
        out["best_model"] = "logreg"
        return out
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for name, model in models.items():
            oof = np.full(len(y), np.nan)
            aucs, f1s = [], []
            for tr, te in skf.split(X, y):
                model.fit(X[tr], y[tr])
                s = model.predict_proba(X[te])[:, 1]
                oof[te] = s
                aucs.append(roc_auc_score(y[te], s))
                f1s.append(f1_score(y[te], (s >= 0.5).astype(int), zero_division=0))
            out["models"][name] = {
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs)),
                "f1_mean": float(np.mean(f1s)),
                "f1_std": float(np.std(f1s)),
                "fold_aucs": [float(a) for a in aucs],
                "oof_scores": oof.tolist(),
            }
    out["best_model"] = max(out["models"], key=lambda k: out["models"][k]["auc_mean"])
    return out


def attack_summary(result: dict) -> dict:
    """Compact view: strongest attacker's AUC/F1 plus both models' AUCs."""
    best = result["best_model"]
    m = result["models"][best]
    return {
        "best_model": best,
        "auc": m["auc_mean"],
        "auc_std": m["auc_std"],
        "f1": m["f1_mean"],
        "f1_std": m["f1_std"],
        "auc_logreg": result["models"]["logreg"]["auc_mean"],
        "auc_mlp": result["models"]["mlp"]["auc_mean"],
    }
