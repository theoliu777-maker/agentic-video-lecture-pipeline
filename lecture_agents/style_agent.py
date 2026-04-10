from __future__ import annotations

import json
from pathlib import Path

from .gemini_client import Gemini
from .io_utils import write_json
from .json_utils import loads_llm_json

# Avoid huge prompts (empty / odd model behavior); style is visible from a sample.
_MAX_TRANSCRIPT_CHARS = 120_000


STYLE_SCHEMA_HINT = {
    "speaker_profile": {
        "tone": "",
        "pacing": "",
        "energy": "",
        "formality": "",
    },
    "delivery_habits": {
        "fillers": [],
        "phrases": [],
        "rhetorical_moves": [],
    },
    "teaching_style": {
        "how_they_frame_ideas": "",
        "how_they_transition": "",
        "how_they_use_examples": "",
    },
    "narration_guidelines": {
        "target_slide_narration_seconds": [50, 90],
        "dos": [],
        "donts": [],
    },
}


def build_style_json(*, transcript_text: str, out_path: Path, llm: Gemini) -> dict:
    snippet = transcript_text.strip()
    if len(snippet) > _MAX_TRANSCRIPT_CHARS:
        snippet = snippet[:_MAX_TRANSCRIPT_CHARS]
        note = f"\n(Transcript truncated to first {_MAX_TRANSCRIPT_CHARS} characters for API limits.)\n"
    else:
        note = "\n"
    prompt = (
        "You are an expert writing coach. Read the instructor transcript and extract a structured speaking-style profile.\n"
        "Respond with JSON only (no markdown, no prose before or after).\n"
        "Use this JSON shape as a guideline (you may add fields, but keep it compact):\n"
        f"{json.dumps(STYLE_SCHEMA_HINT, indent=2)}\n\n"
        f"{note}"
        "Transcript:\n"
        f"{snippet}\n"
    )
    raw = llm.generate_text(prompt=prompt, json_output=True)
    style_obj = loads_llm_json(raw, context="style.json")
    write_json(out_path, style_obj)
    return style_obj
