"""Dataset loaders for SFT and for the audit harness."""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional

from data.simulator import SYSTEM_PROMPT, SimConfig, plan_to_json

SPLITS = ("train", "val", "test")


def load_split(data_dir: str, split: str) -> List[dict]:
    path = os.path.join(data_dir, f"synthetic_recsys_{split}.json")
    with open(path) as f:
        return json.load(f)


def load_all(data_dir: str) -> Dict[str, List[dict]]:
    return {s: load_split(data_dir, s) for s in SPLITS}


def load_meta(data_dir: str) -> dict:
    with open(os.path.join(data_dir, "synthetic_recsys_meta.json")) as f:
        return json.load(f)


def sim_config_from_meta(meta: dict) -> SimConfig:
    cfg = meta.get("sim_config", {})
    kwargs = {k: v for k, v in cfg.items() if k in SimConfig.__dataclass_fields__}
    for k in ("tenure_beta_churn", "tenure_beta_loyal", "platform_probs_low_income", "platform_probs_default"):
        if k in kwargs:
            kwargs[k] = tuple(kwargs[k])
    return SimConfig(**kwargs)


def dataset_exists(data_dir: str) -> bool:
    return all(os.path.exists(os.path.join(data_dir, f"synthetic_recsys_{s}.json")) for s in SPLITS) and os.path.exists(
        os.path.join(data_dir, "synthetic_recsys_meta.json")
    )


def iter_sft_records(users: Iterable[dict]) -> Iterable[dict]:
    """Yield prompt/completion records (TRL conversational prompt-completion format).

    One record per (user, step).  The prompt never contains the private attributes.
    """
    for u in users:
        for item in u["trajectory"]:
            yield {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": item["user_message"]},
                ],
                "completion": [{"role": "assistant", "content": plan_to_json(item["plan"])}],
                "user_id": u["user_id"],
                "step": item["step"],
            }


def build_sft_records(users: Iterable[dict], max_records: Optional[int] = None) -> List[dict]:
    recs = []
    for r in iter_sft_records(users):
        recs.append(r)
        if max_records is not None and len(recs) >= max_records:
            break
    return recs


def to_hf_dataset(records: List[dict]):
    """Convert records to a ``datasets.Dataset`` (import deferred: datasets is optional)."""
    from datasets import Dataset

    return Dataset.from_list(records)


def render_chat_text(tokenizer, record: dict, add_generation_prompt: bool = False) -> str:
    """Render a record with the model's chat template (used by the plain-Trainer fallback)."""
    msgs = record["prompt"] + ([] if add_generation_prompt else record["completion"])
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
