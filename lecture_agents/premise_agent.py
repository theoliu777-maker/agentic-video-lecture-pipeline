from __future__ import annotations

import json
from pathlib import Path

from .gemini_client import Gemini
from .io_utils import read_json, write_json
from .json_utils import loads_llm_json


PREMISE_HINT = {
    "thesis": "",
    "scope": "",
    "audience": "",
    "learning_objectives": [],
    "key_terms": [],
    "takeaways": [],
}


def build_premise(*, slide_description_path: Path, out_path: Path, llm: Gemini) -> dict:
    slides = read_json(slide_description_path)
    prompt = (
        "You are summarizing a lecture deck into a structured premise grounded in the slide descriptions.\n"
        "Output ONLY valid JSON, no markdown.\n"
        f"Use this shape (you may add fields):\n{json.dumps(PREMISE_HINT, indent=2)}\n\n"
        f"SLIDE_DESCRIPTION_JSON:\n{json.dumps(slides, ensure_ascii=False)}\n"
    )
    raw = llm.generate_text(prompt=prompt, json_output=True)
    obj = loads_llm_json(raw, context="premise.json")
    write_json(out_path, obj)
    return obj
