from __future__ import annotations

import json
from pathlib import Path

from .gemini_client import Gemini
from .io_utils import write_text


def generate_video_assembler_script(
    *,
    project_dir: Path,
    slide_images_dir: Path,
    audio_dir: Path,
    output_mp4_path: Path,
    llm: Gemini,
) -> Path:
    """
    Generates a runnable Python script under project_dir that uses ffmpeg to:
    - create one video segment per slide (PNG + MP3)
    - concatenate segments into one MP4 whose duration tracks audio
    """
    prompt = (
        "Write a single-file Python 3.10+ script that assembles a lecture video from per-slide PNG images and MP3 audio.\n"
        "Requirements:\n"
        "- Use subprocess to call ffprobe to get each MP3 duration.\n"
        "- Use ffmpeg to create one MP4 segment per slide with duration matching audio (no long silent tail).\n"
        "- Use ffmpeg concat demuxer to concatenate in order.\n"
        "- Accept CLI args: --slide_images_dir, --audio_dir, --output_mp4\n"
        "- Assume files are named slide_001.png, slide_001.mp3 etc.\n"
        "- Windows compatible quoting.\n"
        "- Print progress.\n"
        "Return ONLY the raw python code, no markdown.\n"
        f"Paths:\n{json.dumps({'slide_images_dir': str(slide_images_dir), 'audio_dir': str(audio_dir), 'output_mp4': str(output_mp4_path)}, indent=2)}\n"
    )
    code = llm.generate_text(prompt=prompt)
    out_path = project_dir / "assemble_video.py"
    write_text(out_path, code + "\n")
    return out_path
