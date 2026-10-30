"""Inference-time logit defenses as Hugging Face ``LogitsProcessor`` objects.

Two processors are implemented:

``UnconstrainedNoiseLogitsProcessor`` (negative baseline)
    z'_v = z_v + N(0, sigma^2) for *every* vocabulary entry.  Large sigma is
    needed to flatten the action distribution, and at that scale the noise
    also overturns the near-deterministic JSON structural tokens, so the
    output stops parsing.  This is the documented failure mode.

``GrammarConstrainedLogitDefense`` (ours)
    At each decoding step the grammar (``defense.grammar``) tells us which
    tokens keep the output a valid dispatch plan.  Inside an enum slot we add
    Gumbel(0, beta) noise scaled by 1/tau *only* to the admissible candidate
    tokens and (optionally) mask everything else:

        z'_v = z_v + xi_v / tau   if v in V_valid,   xi_v ~ Gumbel(0, beta)
        z'_v = z_v                otherwise (structural tokens untouched)

    With ``mask_invalid=True`` (default) the output is valid JSON by
    construction; ``enforce_structure=True`` additionally pins the structural
    tokens so that even a weak policy cannot break the schema.

Both processors work with batched, left-padded generation; call
:meth:`GrammarConstrainedLogitDefense.reset` with the prompt length before
each ``generate`` call so the processor knows where generated text starts.
"""
from __future__ import annotations

from typing import Optional

import torch

try:  # transformers is optional (mock backend does not need it)
    from transformers import LogitsProcessor
except Exception:  # pragma: no cover

    class LogitsProcessor:  # type: ignore
        def __call__(self, input_ids, scores):
            raise NotImplementedError


from defense.grammar import DispatchGrammar, TokenStringIndex


def _gumbel(shape, beta: float, generator: Optional[torch.Generator], device, dtype):
    u = torch.rand(shape, generator=generator, device="cpu", dtype=torch.float32).clamp_(1e-10, 1 - 1e-10)
    g = -beta * torch.log(-torch.log(u))
    return g.to(device=device, dtype=dtype)


class UnconstrainedNoiseLogitsProcessor(LogitsProcessor):
    """Naive Gaussian noise on all vocabulary logits (documented failure baseline)."""

    def __init__(self, sigma: float = 3.0, seed: Optional[int] = None):
        self.sigma = float(sigma)
        self.generator = torch.Generator(device="cpu")
        if seed is not None:
            self.generator.manual_seed(int(seed))
        self.n_calls = 0

    def reset(self, prompt_len: int):  # interface parity with the constrained defense
        return None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        self.n_calls += 1
        if self.sigma <= 0:
            return scores
        noise = torch.randn(scores.shape, generator=self.generator, device="cpu", dtype=torch.float32) * self.sigma
        return scores + noise.to(device=scores.device, dtype=scores.dtype)


class GrammarConstrainedLogitDefense(LogitsProcessor):
    """Grammar-aware Gumbel perturbation restricted to admissible action tokens."""

    def __init__(
        self,
        tokenizer,
        grammar: Optional[DispatchGrammar] = None,
        index: Optional[TokenStringIndex] = None,
        beta: float = 1.0,
        tau: float = 1.0,
        mask_invalid: bool = True,
        enforce_structure: bool = True,
        noise: str = "gumbel",
        seed: Optional[int] = None,
        prompt_len: int = 0,
        slot_betas: Optional[dict] = None,
    ):
        self.tokenizer = tokenizer
        self.grammar = grammar or DispatchGrammar()
        self.index = index or TokenStringIndex.from_hf_tokenizer(tokenizer)
        self.beta, self.tau = float(beta), float(tau)
        # optional per-slot noise scales, e.g. {"channel": 0.5, "delay": 3.0, "action": 0.5}
        self.slot_betas = {k: float(v) for k, v in (slot_betas or {}).items()}
        self.mask_invalid, self.enforce_structure = bool(mask_invalid), bool(enforce_structure)
        self.noise = noise
        self.generator = torch.Generator(device="cpu")
        if seed is not None:
            self.generator.manual_seed(int(seed))
        self.prompt_len = int(prompt_len)
        self._idx_cache = {}
        # telemetry
        self.n_calls = 0
        self.n_decision_points = 0
        self.n_off_grammar = 0

    def reset(self, prompt_len: int):
        self.prompt_len = int(prompt_len)

    def _decode(self, ids: torch.Tensor) -> str:
        ids = ids.tolist()
        # stop at the first EOS/pad so finished rows do not confuse the grammar
        cut = []
        for t in ids:
            if t in self.index.eos_ids or t == getattr(self.tokenizer, "pad_token_id", None):
                break
            cut.append(t)
        return self.tokenizer.decode(cut, skip_special_tokens=True)

    def _allowed_tensor(self, allowed, device):
        key = (allowed, str(device))
        t = self._idx_cache.get(key)
        if t is None:
            t = torch.tensor(allowed, dtype=torch.long, device=device)
            self._idx_cache[key] = t
        return t

    def _keep_mask(self, allowed, vocab_size: int, device):
        """Boolean mask (True = admissible) cached per allowed-set; built with ops that exist on CUDA/MPS/CPU."""
        key = ("mask", allowed, vocab_size, str(device))
        m = self._idx_cache.get(key)
        if m is None:
            m_cpu = torch.zeros(vocab_size, dtype=torch.bool)
            m_cpu[list(allowed)] = True
            m = m_cpu.to(device)
            self._idx_cache[key] = m
        return m

    def beta_for(self, slot: Optional[str]) -> float:
        return self.slot_betas.get(slot, self.beta) if slot else self.beta

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        self.n_calls += 1
        out = scores.clone()
        for b in range(input_ids.shape[0]):
            text = self._decode(input_ids[b, self.prompt_len :])
            st = self.grammar.analyze(text, self.index)
            if st.allowed is None:
                self.n_off_grammar += 1
                continue  # already off-grammar: leave the row alone
            if not st.allowed:
                continue
            row = out[b]
            if st.decision:
                self.n_decision_points += 1
                beta = self.beta_for(st.slot)
                if beta > 0 and self.noise in ("gumbel", "gaussian"):
                    n_groups = len(st.groups)
                    if self.noise == "gumbel":
                        xi = _gumbel((n_groups,), beta, self.generator, row.device, row.dtype)
                    else:
                        xi = (torch.randn((n_groups,), generator=self.generator, device="cpu", dtype=torch.float32) * beta).to(row.device, row.dtype)
                    for g, ids in enumerate(st.groups):
                        gidx = self._allowed_tensor(ids, row.device)
                        row[gidx] = row[gidx] + xi[g] / self.tau  # one shared draw per action value
            apply_mask = self.mask_invalid and (st.decision or self.enforce_structure)
            if apply_mask:
                keep = self._keep_mask(st.allowed, row.numel(), row.device)
                row.masked_fill_(~keep, float("-inf"))
        return out

    def telemetry(self) -> dict:
        return {
            "calls": self.n_calls,
            "decision_points": self.n_decision_points,
            "off_grammar_rows": self.n_off_grammar,
        }
