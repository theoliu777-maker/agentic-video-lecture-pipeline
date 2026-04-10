from __future__ import annotations

import asyncio
from pathlib import Path

import edge_tts

from .io_utils import ensure_dir, read_json


async def _tts_one(*, text: str, out_path: Path, voice: str) -> None:
    ensure_dir(out_path.parent)
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(out_path))


def synthesize_slide_mp3s(*, narration_path: Path, out_dir: Path, voice: str) -> list[Path]:
    ensure_dir(out_dir)
    data = read_json(narration_path)
    slides = data.get("slides", [])

    async def runner() -> list[Path]:
        out_paths: list[Path] = []
        for s in slides:
            idx = int(s["slide_index"])
            text = (s.get("narration") or "").strip()
            out_path = out_dir / f"slide_{idx:03d}.mp3"
            await _tts_one(text=text, out_path=out_path, voice=voice)
            out_paths.append(out_path)
        return out_paths

    return asyncio.run(runner())
