from __future__ import annotations

import json
from pathlib import Path

from .gemini_client import Gemini
from .io_utils import read_json, write_json
from .json_utils import loads_llm_json


ARC_HINT = {
    "phases": [
        {
            "name": "",
            "goal": "",
            "slides_range": [1, 1],
            "beats": [],
        }
    ],
    "throughline": "",
}


def build_arc(*, premise_path: Path, slide_description_path: Path, out_path: Path, llm: Gemini) -> dict:
    premise = read_json(premise_path)
    slides = read_json(slide_description_path)
    prompt = (
        "You are designing a coherent lecture arc consistent with the premise and grounded in the slide descriptions.\n"
        "Output ONLY valid JSON, no markdown.\n"
        f"Use this shape (you may add fields):\n{json.dumps(ARC_HINT, indent=2)}\n\n"
        f"PREMISE_JSON:\n{json.dumps(premise, ensure_ascii=False)}\n\n"
        f"SLIDE_DESCRIPTION_JSON:\n{json.dumps(slides, ensure_ascii=False)}\n"
    )
    raw = llm.generate_text(prompt=prompt, json_output=True)
    obj = loads_llm_json(raw, context="arc.json")
    write_json(out_path, obj)
    return obj
