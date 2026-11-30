"""Run the fixed CPU follow-up configuration after training has finished.

This intentionally uses a small, explicitly labeled real-model cohort; the
larger Bayesian simulation is separate. No test result changes calibration.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if (ROOT / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct").exists():
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-adapter", action="store_true", help="wait for a separately running training job")
    parser.add_argument("--output-dir", default="output/matched_qwen", help="use a new directory for an independent rerun")
    options = parser.parse_args()
    if not (ROOT / "checkpoints/qwen_cpu_final/train_config.json").exists() and not options.wait_for_adapter:
        raise FileNotFoundError("Train checkpoints/qwen_cpu_final first, or pass --wait-for-adapter while training runs.")
    while not (ROOT / "checkpoints/qwen_cpu_final/train_config.json").exists():
        time.sleep(10)
    # This is extra provenance, not a modification to any measured training log.
    def file_hash(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    provenance = {
        "training_command": "python -m models.train_sft --model Qwen/Qwen2.5-0.5B-Instruct --device cpu --quant none --batch-size 4 --grad-accum 2 --epochs 1 --max-train-samples 2000 --eval-samples 200 --output checkpoints/qwen_cpu_final",
        "dataset_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in sorted((ROOT / "data").glob("synthetic_recsys_*.json"))},
        "training_source_sha256": file_hash(ROOT / "models/train_sft.py"),
        "trainer_seed": 0,
        "initialization_note": "The supplied trainer sets its seed through SFTConfig/Trainer; it does not explicitly seed LoRA initialization before constructing SFTTrainer. Saved adapter hashes identify the exact evaluated weights.",
    }
    (ROOT / "checkpoints/qwen_cpu_final/provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    command = [sys.executable, "-X", "utf8", "-u", "run_matched_study.py",
               "--backend", "hf", "--adapter", "checkpoints/qwen_cpu_final",
               "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--device", "cpu",
               "--calibration-users", "60", "--test-users", "120",
               "--seeds", "0", "--calibration-seeds", "100",
               "--batch-size", "24", "--threads", "6",
               "--temperatures", "0.7", "1", "1.5", "2", "3", "4", "6", "8",
               "--output-dir", options.output_dir]
    print("Starting fixed follow-up: " + " ".join(command), flush=True)
    subprocess.run(command, check=True)
