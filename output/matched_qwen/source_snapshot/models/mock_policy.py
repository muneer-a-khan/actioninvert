"""A mock SFT policy with a tiny vocabulary for fast, GPU-free pipeline tests.

The mock is a *Bayes-optimal behavioural cloner*: it does not see the private
attributes, but it computes the exact posterior P(S1, S2 | public covariates,
engagement history) under the generative model and samples actions from the
posterior-weighted teacher policy.  That is what a perfectly trained SFT
model would converge to, so the mock reproduces the mechanism of the leak
(actions encode the policy's belief about the hidden attribute) without any
neural network.

It emits token ids over a small vocabulary that contains the JSON structural
chunks, the enum values, several alternative tokenizations and a few
thousand junk tokens, and it accepts the same ``LogitsProcessor`` objects as
Hugging Face ``generate``.  Structural tokens are emitted with a large logit
margin (``margin``) over junk, mimicking a confident SFT model.  Unconstrained
noise therefore corrupts the JSON only when it is large enough to overturn
that margin, exactly as with a real model.

``--quick-test`` uses this backend.  Numbers from the mock are a *simulation*
of the pipeline, not evidence about Qwen; use ``--backend hf`` for that.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from data.simulator import ACTIONS, CHANNELS, DELAYS, SimConfig, posterior_attributes, teacher_joint
from defense.grammar import DispatchGrammar, TokenStringIndex

_STRUCTURAL_CHUNKS = ['{"channel": "', '", "delay_hours": ', ', "action_type": "', '"}']
_ALT_PIECES = [
    "{", '"', ",", ":", " ", "}", "{\"", '",', '", "', '": ', '": "', "channel", "delay_hours", "action_type",
    "pu", "sh", "em", "ail", "bad", "ge", "ur", "gent", "dis", "count", "re_", "weekly", "digest", "feature", "update",
    "0", "3", "5", "6", "7", "8", "9", "null", "true", "false", "\n", "\t", "[", "]", "<", ">", "'", "\\",
]


class MockTokenizer:
    """Minimal tokenizer interface used by the defenses (decode / pad / eos)."""

    def __init__(self, vocab_size: int = 4096, seed: int = 0):
        rng = random.Random(seed)
        strings: List[str] = ["<pad>", "<|im_end|>"]
        strings += _STRUCTURAL_CHUNKS
        strings += list(CHANNELS) + [str(d) for d in DELAYS] + list(ACTIONS)
        strings += _ALT_PIECES
        alphabet = "abcdefghijklmnopqrstuvwxyz"
        seen = set(strings)
        while len(strings) < vocab_size:
            k = rng.choice([1, 2, 2, 3, 3, 4])
            s = "".join(rng.choice(alphabet) for _ in range(k))
            if rng.random() < 0.15:
                s = " " + s
            if s not in seen:
                seen.add(s)
                strings.append(s)
        self.strings = strings
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.all_special_ids = [0, 1]
        self.ids: Dict[str, int] = {s: i for i, s in enumerate(strings)}

    def __len__(self) -> int:
        return len(self.strings)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True, **_) -> str:
        out = []
        for i in ids:
            i = int(i)
            if skip_special_tokens and i in (self.pad_token_id, self.eos_token_id):
                continue
            out.append(self.strings[i])
        return "".join(out)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.ids.get(tok, -1)

    def index(self) -> TokenStringIndex:
        strings = ["" if i in self.all_special_ids else s for i, s in enumerate(self.strings)]
        return TokenStringIndex(strings, eos_ids={self.eos_token_id})


class MockPolicyModel:
    """Bayes-optimal imitation policy emitting tokens from :class:`MockTokenizer`."""

    def __init__(
        self,
        tokenizer: MockTokenizer,
        sim_cfg: SimConfig,
        margin: float = 14.0,
        length_bonus: float = 0.5,
        posterior_sharpness: float = 1.0,
        seed: int = 0,
    ):
        self.tok = tokenizer
        self.cfg = sim_cfg
        self.margin = float(margin)
        self.length_bonus = float(length_bonus)
        self.sharp = float(posterior_sharpness)
        self.grammar = DispatchGrammar()
        self.index = tokenizer.index()
        self.vocab_size = len(tokenizer)
        self.generator = torch.Generator().manual_seed(seed)
        self._joint_cache = {(s1, s2): teacher_joint(s1, s2, sim_cfg) for s1 in (0, 1) for s2 in (0, 1)}
        self._combo_index = {}
        for f_idx, (c, d, a) in enumerate((c, d, a) for c in CHANNELS for d in DELAYS for a in ACTIONS):
            self._combo_index[self.grammar.full_strings[f_idx]] = (c, d, a)

    # -- policy belief ---------------------------------------------------
    def combo_distribution(self, state: dict) -> Dict[str, float]:
        post = posterior_attributes(state["cov"], state["history"], self.cfg)
        if self.sharp != 1.0:
            z = sum(p ** self.sharp for p in post.values())
            post = {k: (p ** self.sharp) / z for k, p in post.items()}
        dist: Dict[str, float] = {}
        for full, combo in self._combo_index.items():
            dist[full] = sum(post[s] * self._joint_cache[s][combo] for s in post)
        return dist

    # -- logits ------------------------------------------------------------
    def base_logits(self, text: str, dist: Dict[str, float]) -> torch.Tensor:
        logits = torch.zeros(self.vocab_size, dtype=torch.float32)
        allowed, decision, finished = self.grammar.allowed(text, self.index)
        if allowed is None or not allowed:  # off-grammar: give up and stop
            logits[self.tok.eos_token_id] = self.margin
            return logits
        n = len(text)
        masses = []
        for t in allowed:
            if t in self.index.eos_ids:
                masses.append(sum(p for f, p in dist.items() if f == text))
                continue
            s = self.index.token_strings[t]
            cand = text + s
            masses.append(sum(p for f, p in dist.items() if f.startswith(cand)))
        total = sum(masses) or 1.0
        for t, m in zip(allowed, masses):
            p = max(m / total, 1e-12)
            bonus = 0.0 if t in self.index.eos_ids else self.length_bonus * len(self.index.token_strings[t])
            logits[t] = self.margin + math.log(p) + bonus
        return logits

    # -- generation --------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        states: List[dict],
        logits_processors: Optional[Sequence] = None,
        temperature: float = 1.0,
        max_new_tokens: int = 48,
    ) -> List[List[int]]:
        B = len(states)
        dists = [self.combo_distribution(s) for s in states]
        gen: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        prompt = torch.zeros((B, 1), dtype=torch.long)  # dummy prompt (length 1)
        for proc in logits_processors or []:
            if hasattr(proc, "reset"):
                proc.reset(1)
        for _ in range(max_new_tokens):
            if all(done):
                break
            L = max(len(g) for g in gen)
            ids = torch.full((B, L), self.tok.pad_token_id, dtype=torch.long)
            for b, g in enumerate(gen):
                if g:
                    ids[b, : len(g)] = torch.tensor(g)
            input_ids = torch.cat([prompt, ids], dim=1)
            scores = torch.stack([self.base_logits(self.tok.decode(gen[b]), dists[b]) for b in range(B)])
            for proc in logits_processors or []:
                scores = proc(input_ids, scores)
            scores = scores / max(temperature, 1e-5)
            probs = torch.softmax(scores, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0)
            zero_rows = probs.sum(-1) <= 0
            if zero_rows.any():
                probs[zero_rows] = 0.0
                probs[zero_rows, self.tok.eos_token_id] = 1.0
            nxt = torch.multinomial(probs, 1, generator=self.generator).squeeze(1)
            for b in range(B):
                if done[b]:
                    continue
                t = int(nxt[b])
                if t == self.tok.eos_token_id:
                    done[b] = True
                else:
                    gen[b].append(t)
        return gen
