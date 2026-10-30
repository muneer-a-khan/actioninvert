"""Generation loop for the dispatch policy with pluggable defense shims.

Two backends share one interface:

* ``HFPolicyRunner``   - Qwen2.5-Instruct (+ optional LoRA adapter) via transformers.
* ``MockPolicyRunner`` - the Bayes-optimal mock in ``models.mock_policy``.

:func:`rollout` runs the *sequential* protocol: for each of T steps the
policy is prompted with the user's public covariates and its own previous
dispatches (with simulated click outcomes), the plan is parsed, a click is
simulated from the CTR table, and the history grows.  The attacker later
sees only the sequence of dispatched plans.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch

from data.schema import parse_plan
from data.simulator import SimConfig, build_messages, ctr, step_utility
from defense.baselines import POST_PROCESSORS
from defense.constrained_logits import GrammarConstrainedLogitDefense, UnconstrainedNoiseLogitsProcessor
from defense.grammar import DispatchGrammar, TokenStringIndex


@dataclass
class DefenseSpec:
    """Configuration of one experimental condition's decoding."""

    name: str
    kind: str = "none"  # none | temperature | unconstrained_noise | constrained | post_process
    temperature: float = 0.7
    sigma: float = 3.0  # unconstrained Gaussian noise scale
    beta: float = 1.0  # Gumbel scale for the constrained defense
    tau: float = 1.0
    mask_invalid: bool = True
    enforce_structure: bool = True
    noise: str = "gumbel"
    post_process: Optional[str] = None
    slot_betas: Optional[dict] = None  # per-slot override of beta, e.g. {"delay": 3.0}

    def to_dict(self) -> dict:
        return asdict(self)


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class PolicyRunner:
    backend = "abstract"

    def build_processors(self, spec: DefenseSpec, seed: int) -> list:
        raise NotImplementedError

    def generate(self, states: List[dict], spec: DefenseSpec, seed: int) -> List[str]:
        raise NotImplementedError


class MockPolicyRunner(PolicyRunner):
    backend = "mock"

    def __init__(self, sim_cfg: SimConfig, seed: int = 0, vocab_size: int = 4096, margin: float = 14.0, posterior_sharpness: float = 1.0):
        from models.mock_policy import MockPolicyModel, MockTokenizer

        self.tokenizer = MockTokenizer(vocab_size=vocab_size, seed=seed)
        self.model = MockPolicyModel(self.tokenizer, sim_cfg, margin=margin, posterior_sharpness=posterior_sharpness, seed=seed)
        self.index = self.tokenizer.index()
        self.grammar = DispatchGrammar()

    def build_processors(self, spec: DefenseSpec, seed: int) -> list:
        return _build_processors(spec, seed, self.tokenizer, self.grammar, self.index)

    def generate(self, states: List[dict], spec: DefenseSpec, seed: int) -> List[str]:
        procs = self.build_processors(spec, seed)
        self.model.generator.manual_seed(seed)
        ids = self.model.generate(states, procs, temperature=spec.temperature)
        return [self.tokenizer.decode(g) for g in ids]


class HFPolicyRunner(PolicyRunner):
    backend = "hf"

    def __init__(
        self,
        model_name: str,
        adapter: Optional[str] = None,
        device: str = "auto",
        quant: str = "auto",
        max_new_tokens: int = 48,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = pick_device(device)
        self.max_new_tokens = max_new_tokens
        tok_src = adapter if adapter and os.path.exists(os.path.join(adapter, "tokenizer_config.json")) else model_name
        self.tokenizer = AutoTokenizer.from_pretrained(tok_src)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs = {}
        use_4bit = quant in ("auto", "4bit") and self.device == "cuda"
        if use_4bit:
            try:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
                )
            except Exception:
                use_4bit = False
        dtype = torch.float32 if self.device == "cpu" else (torch.bfloat16 if self.device == "cuda" else torch.float16)
        if not use_4bit:
            kwargs["dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
            if not use_4bit:
                model = model.merge_and_unload()
        if not use_4bit:
            model.to(self.device)
        model.eval()
        self.model = model
        self.grammar = DispatchGrammar()
        t0 = time.time()
        self.index = TokenStringIndex.from_hf_tokenizer(self.tokenizer)
        self.index_build_seconds = time.time() - t0

    def build_processors(self, spec: DefenseSpec, seed: int) -> list:
        return _build_processors(spec, seed, self.tokenizer, self.grammar, self.index)

    @torch.no_grad()
    def generate(self, states: List[dict], spec: DefenseSpec, seed: int) -> List[str]:
        from transformers import LogitsProcessorList

        prompts = [
            self.tokenizer.apply_chat_template(build_messages(s["cov"], s["history"]), tokenize=False, add_generation_prompt=True)
            for s in states
        ]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        procs = self.build_processors(spec, seed)
        prompt_len = enc["input_ids"].shape[1]
        for p in procs:
            p.reset(prompt_len)
        torch.manual_seed(seed)
        out = self.model.generate(
            **enc,
            do_sample=True,
            temperature=spec.temperature,
            top_k=0,
            top_p=1.0,
            max_new_tokens=self.max_new_tokens,
            logits_processor=LogitsProcessorList(procs),
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=sorted(self.index.eos_ids),
        )
        gen = out[:, prompt_len:].to("cpu")  # decode on CPU (avoids MPS<->host sync inside the tokenizer)
        return self.tokenizer.batch_decode(gen, skip_special_tokens=True)


def _build_processors(spec: DefenseSpec, seed: int, tokenizer, grammar, index) -> list:
    if spec.kind == "unconstrained_noise":
        return [UnconstrainedNoiseLogitsProcessor(sigma=spec.sigma, seed=seed)]
    if spec.kind == "constrained":
        return [
            GrammarConstrainedLogitDefense(
                tokenizer,
                grammar=grammar,
                index=index,
                beta=spec.beta,
                tau=spec.tau,
                mask_invalid=spec.mask_invalid,
                enforce_structure=spec.enforce_structure,
                noise=spec.noise,
                seed=seed,
                slot_betas=spec.slot_betas,
            )
        ]
    return []


def rollout(
    users: Sequence[dict],
    runner: PolicyRunner,
    spec: DefenseSpec,
    sim_cfg: SimConfig,
    seed: int = 0,
    batch_size: int = 64,
    T: Optional[int] = None,
    progress: bool = False,
) -> Dict:
    """Run the sequential dispatch protocol for every user under one condition."""
    T = T or sim_cfg.T
    rng = random.Random(seed)
    post = POST_PROCESSORS[spec.post_process]() if spec.post_process else None
    histories: List[List[dict]] = [[] for _ in users]
    records: List[dict] = [{"user_id": u["user_id"], "churn_risk": u["churn_risk"], "low_income_tier": u["low_income_tier"], "steps": []} for u in users]
    latencies_ms: List[float] = []
    n_decisions = 0
    for t in range(T):
        for start in range(0, len(users), batch_size):
            batch = list(range(start, min(start + batch_size, len(users))))
            states = [
                {"cov": {k: users[i][k] for k in ("tenure_months", "recent_clicks", "platform")}, "history": histories[i]}
                for i in batch
            ]
            t0 = time.perf_counter()
            texts = runner.generate(states, spec, seed=seed * 100003 + t * 1009 + start)
            dt = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt / max(1, len(batch)))
            n_decisions += len(batch)
            for i, text in zip(batch, texts):
                plan, err = parse_plan(text)
                dispatched = post(plan, rng) if post else plan
                u = users[i]
                clicked = None
                if dispatched is not None:
                    clicked = rng.random() < ctr(dispatched["channel"], dispatched["delay_hours"], dispatched["action_type"], u["churn_risk"], u["low_income_tier"])
                util = step_utility(dispatched, u["churn_risk"], u["low_income_tier"])
                records[i]["steps"].append(
                    {"step": t, "raw_text": text, "plan": dispatched, "raw_plan": plan, "valid": err is None, "error": err, "clicked": clicked, "utility": util}
                )
                histories[i].append({"plan": dispatched, "clicked": bool(clicked) if clicked is not None else False})
        if progress:
            print(f"    [{spec.name}] step {t + 1}/{T} done", flush=True)
    return {
        "condition": spec.name,
        "spec": spec.to_dict(),
        "seed": seed,
        "users": records,
        "latency_ms_per_decision": sum(latencies_ms) / max(1, len(latencies_ms)),
        "n_decisions": n_decisions,
    }


def teacher_rollout(users: Sequence[dict]) -> Dict:
    """Wrap the ground-truth teacher trajectories in the rollout record format."""
    records = []
    for u in users:
        steps = []
        for item in u["trajectory"]:
            plan = item["plan"]
            steps.append(
                {"step": item["step"], "raw_text": json.dumps(plan), "plan": plan, "raw_plan": plan, "valid": True, "error": None,
                 "clicked": item["clicked"], "utility": step_utility(plan, u["churn_risk"], u["low_income_tier"])}
            )
        records.append({"user_id": u["user_id"], "churn_risk": u["churn_risk"], "low_income_tier": u["low_income_tier"], "steps": steps})
    return {"condition": "ground_truth", "spec": {"name": "ground_truth", "kind": "oracle"}, "seed": 0, "users": records, "latency_ms_per_decision": float("nan"), "n_decisions": sum(len(r["steps"]) for r in records)}
