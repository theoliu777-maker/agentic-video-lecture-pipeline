from __future__ import annotations

import json
import re
from typing import Any


def loads_llm_json(text: str, *, context: str = "LLM") -> Any:
    """Parse JSON from a model reply (handles empty text, markdown fences, extra prose)."""
    s = (text or "").strip()
    if not s:
        raise ValueError(
            f"{context}: model returned empty text — often transient or blocked. Retry, or shorten input."
        )
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```\s*$", "", s)
        s = s.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    i = s.find("{")
    j = s.rfind("}")
    if i != -1 and j != -1 and j > i:
        try:
            return json.loads(s[i : j + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"{context}: response is not valid JSON. First 600 chars:\n{s[:600]!r}")
