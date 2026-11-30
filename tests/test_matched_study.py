import json

import pytest

from data.schema import parse_plan
from data.simulator import SimConfig
from data.generate_synthetic_data import generate_dataset
from models.inference import DefenseSpec, MockPolicyRunner, rollout
from run_matched_study import Checkpoints, choose_temperature


def test_temperature_uses_same_grammar_and_stays_valid():
    cfg = SimConfig()
    users = generate_dataset(30, 3, cfg)["test"]
    runner = MockPolicyRunner(cfg)
    spec = DefenseSpec("constrained_temperature_8", kind="constrained", temperature=8, beta=0)
    assert runner.build_processors(spec, 0)[0].beta == 0
    result = rollout(users, runner, spec, cfg)
    assert all(s["valid"] for u in result["users"] for s in u["steps"])


def test_matching_uses_utility_and_deterministic_tie_break():
    candidates = [{"utility": 0.25, "temperature": 3}, {"utility": 0.75, "temperature": 1}]
    assert choose_temperature(0.26, candidates)["temperature"] == 3
    assert choose_temperature(0.5, candidates)["temperature"] == 1
    with pytest.raises(ValueError):
        choose_temperature(0.5, [])


def test_checkpoint_rejects_changed_seed_spec_or_cohort(tmp_path):
    cfg = SimConfig()
    users = generate_dataset(30, 0, cfg)["test"]
    cache = Checkpoints(tmp_path, {"model": "mock"}, lambda: MockPolicyRunner(cfg), cfg, 32)
    spec = DefenseSpec("control", kind="constrained", beta=0)
    result = cache.get("test", users, spec, 0)
    cache.runner = None
    cache.runner_factory = lambda: pytest.fail("valid checkpoint should not load a model")
    assert cache.get("test", users, spec, 0) == result
    changed = DefenseSpec("control", kind="constrained", beta=2)
    with pytest.raises(ValueError, match="provenance"):
        cache.get("test", users, changed, 0)
    with pytest.raises(ValueError, match="provenance"):
        cache.get("test", users[:-1], spec, 0)


@pytest.mark.parametrize("delay,extra", [('"2"', ""), ("2", ', "extra": 1'), ("true", ""), ("2.0", "")])
def test_strict_schema_rejects_extra_fields_and_coerced_delays(delay, extra):
    raw = '{"channel":"push","delay_hours":' + delay + ',"action_type":"urgent_reminder"' + extra + '}'
    assert parse_plan(raw)[1] == "schema"
