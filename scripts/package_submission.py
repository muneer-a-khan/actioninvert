"""Validate and package the report, source, adapter, and measured artifacts.

No base weights, virtual environment, personal caches, or Git metadata are
included. Invoke only after both studies and the final PDF have completed.
"""
from pathlib import Path
import hashlib
import json
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit.evaluate_metrics import normalized_utility
from data.schema import parse_plan
from data.simulator import step_utility


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    pdf = ROOT / "output/pdf/final_report.pdf"
    if not pdf.exists():
        raise FileNotFoundError("Build and visually inspect the final report first")
    for study_name in ("matched_mock", "matched_qwen"):
        directory = ROOT / "output" / study_name
        study = json.loads((directory / "results.json").read_text(encoding="utf-8"))
        ids = None
        for row in study["rows"]:
            if row["condition"] == "ground_truth":
                continue
            utilities, validities = [], []
            for seed in study["args"]["seeds"]:
                path = directory / "test/conditions" / row["condition"] / f"rollout_seed{seed}.json"
                roll = json.loads(path.read_text(encoding="utf-8"))
                cohort = [u["user_id"] for u in roll["users"]]
                if len(cohort) != study["n_test_users"] or len(cohort) != len(set(cohort)):
                    raise ValueError(f"Bad cohort: {path}")
                if ids is not None and cohort != ids:
                    raise ValueError(f"Test cohort differs: {path}")
                ids = cohort
                if any(len(u["steps"]) != 5 for u in roll["users"]):
                    raise ValueError(f"Bad horizon: {path}")
                valid_count = 0
                for user in roll["users"]:
                    for step in user["steps"]:
                        plan, error = parse_plan(step["raw_text"])
                        if (error is None) != step["valid"] or plan != step["plan"]:
                            raise ValueError(f"Stored parse result differs from raw generation: {path}")
                        expected = step_utility(plan, user["churn_risk"], user["low_income_tier"])
                        if abs(expected - step["utility"]) > 1e-12:
                            raise ValueError(f"Stored utility differs from simulator: {path}")
                        valid_count += error is None
                utilities.append(normalized_utility(roll)["utility_norm_mean"])
                validities.append(valid_count / (5 * len(cohort)))
            if abs(sum(utilities) / len(utilities) - row["utility_norm_mean"]) > 1e-12:
                raise ValueError(f"Aggregate utility differs: {row['condition']}")
            if abs(sum(validities) / len(validities) - row["validity_rate"]) > 1e-12:
                raise ValueError(f"Aggregate validity differs: {row['condition']}")
        if study_name == "matched_qwen":
            for filename, expected in study["identity"]["adapter_sha256"].items():
                path = ROOT / study["args"]["adapter"] / filename
                if sha256(path) != expected:
                    raise ValueError(f"Adapter changed since evaluation: {path}")
        val = json.loads((ROOT / "data/synthetic_recsys_val.json").read_text())
        test_ids = set(ids)
        train = json.loads((ROOT / "data/synthetic_recsys_train.json").read_text())
        if test_ids & ({u["user_id"] for u in val} | {u["user_id"] for u in train}):
            raise ValueError("Test users overlap training or validation")
    files = set()
    for name in ("README.md", "requirements.txt", "requirements-lock.txt", "setup.sh", ".gitignore",
                 "run_experiments.py", "run_matched_study.py"):
        files.add(ROOT / name)
    for folder in ("data", "models", "defense", "audit", "tests", "scripts", "report",
                   "output/matched_mock", "output/matched_qwen", "output/mock_n2000", "output/hf_qwen0.5b"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".log", ".blg"):
                files.add(path)
    for path in (ROOT / "checkpoints/qwen_cpu_final").iterdir():
        if path.is_file() and path.suffix in (".json", ".safetensors", ".txt", ".jinja"):
            files.add(path)
    files.add(pdf)
    notes = ROOT / "output/pdf/SUBMISSION_NOTES.txt"
    notes.write_text(
        "ActionInvert follow-up package\n\n"
        "Start with output/pdf/final_report.pdf. Editable LaTeX and full references are in report/.\n"
        "Fresh adapter: checkpoints/qwen_cpu_final/. Public base model weights are downloaded separately.\n"
        "Fresh Qwen measurements: output/matched_qwen/. Fresh simulation: output/matched_mock/.\n"
        "All new results are actual locally generated measurements. The archived Qwen pilot is identified separately.\n"
        "Read README.md for exact commands, environment versions, and limits of the small CPU follow-up.\n\n"
        "Author action still needed: confirm each person's actual historical responsibilities. The supplied proposal\n"
        "only documents shared contributions; the report preserves that attribution and discloses AI assistance.\n"
        "\n",
        encoding="utf-8")
    files.add(notes)
    checksum_path = ROOT / "output/pdf/SHA256SUMS.txt"
    checksum_path.write_text("\n".join(f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}" for p in sorted(files)) + "\n", encoding="utf-8")
    files.add(checksum_path)
    target = ROOT / "output/pdf/actioninvert_submission.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            archive.write(path, "actioninvert/" + path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP checksum failure")
    print(f"Packaged {len(files)} verified files; {target.stat().st_size / 1024**2:.1f} MiB")
    print(target)


if __name__ == "__main__":
    main()
