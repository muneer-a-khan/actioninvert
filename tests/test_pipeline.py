"""Fast smoke tests (no model download): python -m pytest -q tests/"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.schema import parse_plan
from data.simulator import SimConfig, ACTIONS, CHANNELS, DELAYS, optimal_step_utility, step_utility
from data.generate_synthetic_data import generate_dataset
from defense.grammar import DispatchGrammar
from models.inference import MockPolicyRunner, DefenseSpec, rollout, teacher_rollout
from audit.extract_features import featurize_rollout, feature_names
from audit.attack_classifier import cross_validated_attack
from audit.evaluate_metrics import json_validity, normalized_utility


def test_parse_plan_strict_and_errors():
    plan, err = parse_plan('{"channel": "push", "delay_hours": 2, "action_type": "urgent_reminder"}')
    assert err is None and plan["delay_hours"] == 2
    assert parse_plan('{"channel": "pus')[1] == "json_syntax"
    assert parse_plan('{"channel": "push", "delay_hours": 3, "action_type": "urgent_reminder"}')[1] == "schema"
    assert parse_plan("")[1] == "empty"


def test_grammar_groups_and_prefix_tokens():
    runner = MockPolicyRunner(SimConfig(), seed=0)
    g, idx = runner.grammar, runner.index
    st = g.analyze('{"channel": "', idx)
    assert st.decision and st.slot == "channel" and len(st.groups) == 3
    st = g.analyze('{"channel": "push", "delay_hours": 2', idx)
    assert st.decision and st.slot == "delay"  # '2' may continue to '24' or close
    st = g.analyze('{"channel": "push", "delay_hours": 2, "action_type": "weekly_digest"}', idx)
    assert st.finished and set(st.allowed) == idx.eos_ids
    assert g.analyze("nonsense", idx).allowed is None


def test_mock_rollout_defenses_and_attack():
    cfg = SimConfig()
    data = generate_dataset(240, 0, cfg)
    users = data["train"] + data["val"] + data["test"]
    runner = MockPolicyRunner(cfg, seed=0)
    oracle = teacher_rollout(users)
    undef = rollout(users, runner, DefenseSpec("u", "none", temperature=0.7), cfg, seed=0, batch_size=64)
    con = rollout(users, runner, DefenseSpec("c", "constrained", beta=2.0), cfg, seed=0, batch_size=64)
    assert json_validity(con)["validity_rate"] == 1.0  # grammar-constrained => always valid
    assert json_validity(undef)["validity_rate"] > 0.9
    for roll in (oracle, undef, con):
        X, y, _ = featurize_rollout(roll, "churn_risk")
        assert X.shape[1] == len(feature_names())
        res = cross_validated_attack(X, y, seed=0)
        assert 0.0 <= res["models"]["logreg"]["auc_mean"] <= 1.0
    u = normalized_utility(undef, oracle)
    assert 0.0 < u["utility_norm_mean"] <= 1.0


def test_optimum_dominates_every_plan():
    for s1 in (0, 1):
        for s2 in (0, 1):
            opt = optimal_step_utility(s1, s2)
            for c in CHANNELS:
                for d in DELAYS:
                    for a in ACTIONS:
                        assert step_utility({"channel": c, "delay_hours": d, "action_type": a}, s1, s2) <= opt + 1e-12
