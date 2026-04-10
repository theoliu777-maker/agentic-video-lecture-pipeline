from __future__ import annotations

import json
from pathlib import Path

from .gemini_client import Gemini
from .io_utils import read_json, write_json
from .json_utils import loads_llm_json


def _load_image_bytes(path: Path) -> bytes:
    return path.read_bytes()


def build_narrations_chained(
    *,
    slide_image_paths: list[Path],
    style_path: Path,
    premise_path: Path,
    arc_path: Path,
    slide_description_path: Path,
    out_path: Path,
    llm: Gemini,
) -> dict:
    style = read_json(style_path)
    premise = read_json(premise_path)
    arc = read_json(arc_path)
    slide_desc = read_json(slide_description_path)

    slides_by_idx = {s["slide_index"]: s for s in slide_desc.get("slides", [])}

    results: list[dict] = []
    for idx, img_path in enumerate(slide_image_paths, start=1):
        prior_narr = [{"slide_index": r["slide_index"], "narration": r["narration"]} for r in results]
        this_desc = slides_by_idx.get(idx)

        if idx == 1:
            title_instruction = (
                "This is the TITLE slide. The speaker must introduce themselves (briefly) and give a short overview of the lecture topic.\n"
            )
        else:
            title_instruction = ""

        prompt = (
            "You are writing a natural spoken narration for a lecture video, one slide at a time.\n"
            "You will be given: the CURRENT slide image, style.json, premise.json, arc.json, slide descriptions, and ALL PRIOR narrations.\n"
            "Write ONLY the narration for the current slide.\n"
            "Constraints:\n"
            "- Sound like the instructor style.\n"
            "- Be concise and aligned with the slide content.\n"
            "- Avoid reading the slide verbatim; explain and connect ideas.\n"
            "- Target ~60-110 seconds per slide unless the slide is very light.\n"
            f"{title_instruction}"
            "Output ONLY valid JSON (no markdown) with this shape:\n"
            '{ "slide_index": <int>, "narration": <string> }\n\n'
            f"STYLE_JSON:\n{json.dumps(style, ensure_ascii=False)}\n\n"
            f"PREMISE_JSON:\n{json.dumps(premise, ensure_ascii=False)}\n\n"
            f"ARC_JSON:\n{json.dumps(arc, ensure_ascii=False)}\n\n"
            f"CURRENT_SLIDE_DESCRIPTION_JSON:\n{json.dumps(this_desc, ensure_ascii=False)}\n\n"
            f"PRIOR_NARRATIONS_JSON:\n{json.dumps(prior_narr, ensure_ascii=False)}\n"
        )

        raw = llm.generate_vision(
            prompt=prompt, image_bytes=_load_image_bytes(img_path), json_output=True
        )
        obj = loads_llm_json(raw, context=f"narration slide {idx}")
        obj["slide_index"] = idx
        obj["image_file"] = img_path.name
        obj["slide_description"] = this_desc
        results.append(obj)

    out_obj = {"slides": results}
    write_json(out_path, out_obj)
    return out_obj
