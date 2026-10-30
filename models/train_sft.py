"""Supervised fine-tuning of the dispatch policy with LoRA / QLoRA.

Base model: Qwen/Qwen2.5-1.5B-Instruct (use Qwen/Qwen2.5-0.5B-Instruct on
CPU / Apple Silicon or in CI).  4-bit NF4 quantisation is used automatically
when CUDA + bitsandbytes are available; ``--device cpu|mps`` forces full
precision on those devices.

The policy is trained by behavioural cloning on the teacher trajectories.
The prompt never contains the private attributes; the model only sees public
covariates and the engagement history.

Usage:
    python -m models.train_sft --model Qwen/Qwen2.5-0.5B-Instruct --epochs 2 --device mps
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from typing import Optional

import torch

from data.dataset import build_sft_records, load_split

LORA_TARGETS = ["q_proj", "v_proj"]


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    data_dir: str = "data",
    output_dir: str = "checkpoints/sft_policy",
    epochs: float = 2.0,
    lr: float = 2e-4,
    batch_size: int = 8,
    grad_accum: int = 2,
    max_length: int = 384,
    device: str = "auto",
    quant: str = "auto",
    max_train_samples: Optional[int] = None,
    max_steps: int = -1,
    eval_samples: int = 200,
    seed: int = 0,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    gradient_checkpointing: bool = False,
) -> str:
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    device = pick_device(device)
    print(f"[sft] device={device} model={model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_4bit = quant in ("auto", "4bit") and device == "cuda"
    model_kwargs = {}
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
            )
            model_kwargs["device_map"] = {"": 0}
        except Exception as e:  # bitsandbytes missing
            print(f"[sft] 4-bit unavailable ({e}); falling back to bf16")
            use_4bit = False
    if not use_4bit:
        model_kwargs["dtype"] = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gradient_checkpointing)
    elif device != "cpu":
        model.to(device)
    model.config.use_cache = False

    train_users = load_split(data_dir, "train")
    val_users = load_split(data_dir, "val")
    train_recs = build_sft_records(train_users, max_train_samples)
    val_recs = build_sft_records(val_users, eval_samples)
    keep = ("prompt", "completion")
    train_ds = Dataset.from_list([{k: r[k] for k in keep} for r in train_recs])
    val_ds = Dataset.from_list([{k: r[k] for k in keep} for r in val_recs]) if eval_samples > 0 else None
    print(f"[sft] train examples={len(train_ds)} val examples={0 if val_ds is None else len(val_ds)}")

    lora = LoraConfig(r=lora_r, lora_alpha=lora_alpha, target_modules=LORA_TARGETS, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM")

    cfg_kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        seed=seed,
        bf16=(device == "cuda"),
        fp16=False,
        gradient_checkpointing=gradient_checkpointing,
        use_cpu=(device == "cpu"),
        dataloader_pin_memory=False,
    )
    if val_ds is not None:
        cfg_kwargs["eval_strategy"] = "epoch"
    sig = inspect.signature(SFTConfig.__init__).parameters
    if "max_length" in sig:
        cfg_kwargs["max_length"] = max_length
    elif "max_seq_length" in sig:
        cfg_kwargs["max_seq_length"] = max_length
    if "completion_only_loss" in sig:
        cfg_kwargs["completion_only_loss"] = True
    if "packing" in sig:
        cfg_kwargs["packing"] = False
    cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in sig}
    args = SFTConfig(**cfg_kwargs)

    trainer_kwargs = dict(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, peft_config=lora)
    tsig = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs["processing_class" if "processing_class" in tsig else "tokenizer"] = tokenizer
    trainer = SFTTrainer(**trainer_kwargs)

    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0
    os.makedirs(output_dir, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    meta = {
        "base_model": model_name,
        "device": device,
        "quant": "4bit" if use_4bit else "none",
        "epochs": epochs,
        "max_steps": max_steps,
        "lr": lr,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_length": max_length,
        "lora": {"r": lora_r, "alpha": lora_alpha, "dropout": lora_dropout, "targets": LORA_TARGETS},
        "n_train_examples": len(train_ds),
        "train_seconds": elapsed,
        "log_history": trainer.state.log_history,
    }
    with open(os.path.join(output_dir, "train_config.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[sft] saved adapter to {output_dir} ({elapsed / 60:.1f} min)")
    return output_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--output", default="checkpoints/sft_policy")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--quant", default="auto", choices=["auto", "4bit", "none"])
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--eval-samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    a = ap.parse_args(argv)
    train(
        model_name=a.model, data_dir=a.data_dir, output_dir=a.output, epochs=a.epochs, lr=a.lr, batch_size=a.batch_size,
        grad_accum=a.grad_accum, max_length=a.max_length, device=a.device, quant=a.quant, max_train_samples=a.max_train_samples,
        max_steps=a.max_steps, eval_samples=a.eval_samples, seed=a.seed, gradient_checkpointing=a.gradient_checkpointing,
    )


if __name__ == "__main__":
    main()
