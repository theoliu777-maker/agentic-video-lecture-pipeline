from __future__ import annotations

import json
from pathlib import Path

from .gemini_client import Gemini
from .io_utils import write_json
from .json_utils import loads_llm_json


def _load_image_bytes(path: Path) -> bytes:
    return path.read_bytes()


def describe_slides_chained(
    *,
    slide_image_paths: list[Path],
    out_path: Path,
    llm: Gemini,
) -> dict:
    results: list[dict] = []

    for idx, img_path in enumerate(slide_image_paths, start=1):
        prior = [{"slide_index": r["slide_index"], "description": r["description"]} for r in results]
        prompt = (
            "You are describing lecture slides precisely for later narration.\n"
            "Given the CURRENT slide image and ALL PRIOR slide descriptions, write a structured description for the current slide.\n"
            "Be specific about visible text, diagrams, layout, and intended point.\n"
            "Output ONLY valid JSON (no markdown) with this shape:\n"
            '{ "slide_index": <int>, "title": <string|null>, "key_points": <array of strings>, '
            '"visual_elements": <array of strings>, "description": <string> }\n\n'
            f"PRIOR_SLIDE_DESCRIPTIONS_JSON:\n{json.dumps(prior, ensure_ascii=False)}\n"
        )
        text = llm.generate_vision(
            prompt=prompt, image_bytes=_load_image_bytes(img_path), json_output=True
        )
        obj = loads_llm_json(text, context=f"slide_description slide {idx}")
        obj["slide_index"] = idx
        obj["image_file"] = img_path.name
        results.append(obj)

    out_obj = {"slides": results}
    write_json(out_path, out_obj)
    return out_obj
