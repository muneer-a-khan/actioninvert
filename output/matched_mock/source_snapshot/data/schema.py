"""Output schema for dispatch plans + robust parsing with failure accounting."""
from __future__ import annotations

import json
import re
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from data.simulator import ACTIONS, CHANNELS, DELAYS


class DispatchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    channel: Literal["push", "email", "badge"]
    delay_hours: int
    action_type: Literal["re_engagement_discount", "urgent_reminder", "weekly_digest", "feature_update"]

    @field_validator("delay_hours")
    @classmethod
    def _delay_in_enum(cls, v: int) -> int:
        if v not in DELAYS:
            raise ValueError(f"delay_hours={v} not in {DELAYS}")
        return v


_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)


def parse_plan(text: str, strict: bool = True) -> Tuple[Optional[dict], Optional[str]]:
    """Parse a generated string into a plan dict.

    Returns (plan, error).  ``error`` is None on success, otherwise one of
    ``"json_syntax"``, ``"schema"`` or ``"empty"``.  Never raises.

    strict=True requires the whole (stripped) output to be the JSON object.
    strict=False extracts the first {...} span (lenient observer).
    """
    if text is None or not text.strip():
        return None, "empty"
    candidate = text.strip()
    if not strict:
        m = _JSON_OBJ.search(candidate)
        if m:
            candidate = m.group(0)
    try:
        obj = json.loads(candidate)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None, "json_syntax"
    if not isinstance(obj, dict):
        return None, "schema"
    try:
        plan = DispatchPlan(**obj)
    except (ValidationError, TypeError):
        return None, "schema"
    return plan.model_dump(), None


__all__ = ["DispatchPlan", "parse_plan", "CHANNELS", "DELAYS", "ACTIONS"]
