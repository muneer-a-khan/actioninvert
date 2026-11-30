"""A tiny grammar for the dispatch-plan JSON and a token-string index.

The grammar is the set of 3 x 7 x 4 = 84 canonical JSON strings

    {"channel": "<c>", "delay_hours": <d>, "action_type": "<a>"}

Given the text generated so far, :meth:`DispatchGrammar.allowed` returns the
token ids that keep the output inside the grammar, whether the current
position is a *decision point* (candidate completions disagree on the next
character, i.e. the model is choosing an enum value) and whether the plan is
complete (only EOS is allowed).

This works for any tokenizer, including ones where an enum value spans
several tokens ("badge" -> "bad" + "ge") or where a token spans a value and
the following delimiter ("push\"").  It is tokenizer-agnostic because it
reasons about the *strings* tokens decode to rather than token ids.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from data.simulator import ACTIONS, CHANNELS, DELAYS, plan_to_json


class TokenStringIndex:
    """Maps decoded token strings -> token ids for a vocabulary."""

    def __init__(self, token_strings: Sequence[str], eos_ids: Iterable[int]):
        self.token_strings = list(token_strings)
        self.vocab_size = len(self.token_strings)
        self.eos_ids: FrozenSet[int] = frozenset(int(i) for i in eos_ids)
        self.str_to_ids: Dict[str, List[int]] = {}
        for i, s in enumerate(self.token_strings):
            if not s:
                continue
            self.str_to_ids.setdefault(s, []).append(i)
        self.max_token_len = max((len(s) for s in self.str_to_ids), default=1)

    @classmethod
    def from_hf_tokenizer(cls, tokenizer) -> "TokenStringIndex":
        n = len(tokenizer)
        strings = []
        special = set(tokenizer.all_special_ids)
        for i in range(n):
            if i in special:
                strings.append("")
                continue
            try:
                strings.append(tokenizer.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False))
            except Exception:  # pragma: no cover - defensive
                strings.append("")
        eos = {tokenizer.eos_token_id}
        # Qwen chat models end assistant turns with <|im_end|>; include it too.
        for tok in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
                eos.add(tid)
        eos.discard(None)
        return cls(strings, eos)


@dataclass(frozen=True)
class GrammarStep:
    """What the grammar says about the next token given the text so far."""

    allowed: Optional[Tuple[int, ...]]  # None => text already left the grammar
    decision: bool  # candidates disagree on the next character (an enum value is being chosen)
    finished: bool  # a complete plan has been emitted; EOS is allowed
    groups: Tuple[Tuple[int, ...], ...]  # allowed tokens grouped by the set of plans they commit to
    slot: Optional[str]  # "channel" | "delay" | "action" at a decision point, else None


class DispatchGrammar:
    TEMPLATE_PREFIX = '{"channel": "'
    _DELAY_MARK = '", "delay_hours": '
    _ACTION_MARK = ', "action_type": "'

    def __init__(self, channels=CHANNELS, delays=DELAYS, actions=ACTIONS):
        self.channels, self.delays, self.actions = list(channels), list(delays), list(actions)
        self.full_strings: List[str] = [
            plan_to_json({"channel": c, "delay_hours": d, "action_type": a})
            for c in self.channels
            for d in self.delays
            for a in self.actions
        ]
        self.max_len = max(len(s) for s in self.full_strings)
        self._cache: Dict[Tuple[int, str], GrammarStep] = {}
        self._completable_cache: Dict[Tuple[int, str], bool] = {}

    def remaining(self, text: str) -> List[str]:
        """Suffixes that would complete ``text`` into a valid plan (empty if off-grammar)."""
        n = len(text)
        return [s[n:] for s in self.full_strings if s.startswith(text)]

    def analyze(self, text: str, index: TokenStringIndex) -> GrammarStep:
        key = (id(index), text)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        n = len(text)
        compatible = [f for f in self.full_strings if f.startswith(text)]
        if not compatible:
            step = GrammarStep(None, False, False, (), None)
        else:
            rem = [f[n:] for f in compatible]
            finished = any(r == "" for r in rem)
            maxk = index.max_token_len
            groups: Dict[Tuple[str, ...], List[int]] = {}
            if finished:
                groups[(text,)] = sorted(index.eos_ids)
            seen_prefixes: Set[str] = set()
            for r in rem:
                for k in range(1, min(len(r), maxk) + 1):
                    pref = r[:k]
                    if pref in seen_prefixes:
                        continue
                    seen_prefixes.add(pref)
                    ids = index.str_to_ids.get(pref)
                    if not ids:
                        continue
                    cand = text + pref
                    if not self._completable(cand, index):
                        continue  # dead end: no token sequence can finish the plan from here
                    gkey = tuple(f for f in compatible if f.startswith(cand))
                    groups.setdefault(gkey, []).extend(ids)
            allowed = tuple(sorted({t for ids in groups.values() for t in ids}))
            decision = len({r[:1] for r in rem if r}) > 1
            slot = None
            if decision:
                slot = "channel" if self._DELAY_MARK not in text else ("delay" if self._ACTION_MARK not in text else "action")
            step = GrammarStep(allowed, decision, finished, tuple(tuple(sorted(set(v))) for v in groups.values()), slot)
        self._cache[key] = step
        return step

    def _completable(self, text: str, index: TokenStringIndex) -> bool:
        """Can ``text`` be extended to a full plan using tokens of this vocabulary?"""
        key = (id(index), text)
        hit = self._completable_cache.get(key)
        if hit is not None:
            return hit
        n = len(text)
        rem = [f[n:] for f in self.full_strings if f.startswith(text)]
        ok = False
        if rem:
            if any(r == "" for r in rem):
                ok = True
            else:
                maxk = index.max_token_len
                tried: Set[str] = set()
                for r in rem:
                    for k in range(1, min(len(r), maxk) + 1):
                        pref = r[:k]
                        if pref in tried or pref not in index.str_to_ids:
                            continue
                        tried.add(pref)
                        if self._completable(text + pref, index):
                            ok = True
                            break
                    if ok:
                        break
        self._completable_cache[key] = ok
        return ok

    def allowed(self, text: str, index: TokenStringIndex) -> Tuple[Optional[Tuple[int, ...]], bool, bool]:
        """Return (allowed_token_ids, is_decision_point, is_finished); allowed is None off-grammar."""
        st = self.analyze(text, index)
        return st.allowed, st.decision, st.finished

    def slot_at(self, text: str) -> Optional[str]:
        """Name of the enum slot being decided at ``text`` (channel/delay/action) or None."""
        rem = self.remaining(text)
        if len({r[:1] for r in rem}) <= 1:
            return None
        return "channel" if self._DELAY_MARK not in text else ("delay" if self._ACTION_MARK not in text else "action")
