from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from lecture_agents.arc_agent import build_arc
from lecture_agents.config import PipelineConfig
from lecture_agents.gemini_client import Gemini, GeminiModels
from lecture_agents.io_utils import ensure_dir, env, env_model_list, write_text
from lecture_agents.narration_agent import build_narrations_chained
from lecture_agents.premise_agent import build_premise
from lecture_agents.rasterize import rasterize_pdf_to_pngs
from lecture_agents.slide_description_agent import describe_slides_chained
from lecture_agents.style_agent import build_style_json
from lecture_agents.transcript import docx_to_text
from lecture_agents.tts_agent import synthesize_slide_mp3s
from lecture_agents.video_codegen_agent import generate_video_assembler_script


def _run_py(script_path: Path, args: list[str]) -> None:
    cmd = [sys.executable, str(script_path), *args]
    proc = subprocess.run(cmd, shell=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Script failed ({proc.returncode}): {cmd}")


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    # Always load .env next to this script (works even if cwd is elsewhere).
    load_dotenv(repo_root / ".env")
    pdf_path = repo_root / "Lecture_17_AI_screenplays.pdf"
    transcript_docx_path = repo_root / "Lecture 11 Section 2.docx"

    cfg = PipelineConfig(
        repo_root=repo_root,
        pdf_path=pdf_path,
        transcript_docx_path=transcript_docx_path,
        gemini_api_key=env("GEMINI_API_KEY"),
        # 2.0-*-lite models may return 404 for new API keys; use current 2.5 Flash family.
        gemini_model_text=env("GEMINI_MODEL_TEXT", "gemini-2.5-flash") or "gemini-2.5-flash",
        gemini_model_vision=env("GEMINI_MODEL_VISION", "gemini-2.5-flash") or "gemini-2.5-flash",
        tts_voice=env("EDGE_TTS_VOICE", "en-US-JennyNeural") or "en-US-JennyNeural",
    )

    if not cfg.pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF at {cfg.pdf_path}")
    if not cfg.transcript_docx_path.exists():
        raise FileNotFoundError(f"Missing transcript DOCX at {cfg.transcript_docx_path}")

    ensure_dir(cfg.projects_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_dir = ensure_dir(cfg.projects_dir / f"project_{ts}")
    slide_images_dir = ensure_dir(project_dir / "slide_images")
    audio_dir = ensure_dir(project_dir / "audio")

    style_path = cfg.repo_root / "style.json"
    slide_description_path = project_dir / "slide_description.json"
    premise_path = project_dir / "premise.json"
    arc_path = project_dir / "arc.json"
    narration_path = project_dir / "slide_description_narration.json"

    transcript_text = docx_to_text(cfg.transcript_docx_path)
    write_text(project_dir / "transcript_extracted.txt", transcript_text)

    if not cfg.gemini_api_key or cfg.gemini_api_key.strip() in ("", "YOUR_KEY_HERE"):
        raise RuntimeError(
            "GEMINI_API_KEY is missing or still set to the placeholder.\n"
            f"Edit this file (UTF-8): {repo_root / '.env'}\n"
            "Line must look like: GEMINI_API_KEY=your_real_key_here\n"
            "Or in PowerShell: $env:GEMINI_API_KEY='your_real_key_here'\n"
            "Run with: .\\.venv\\Scripts\\python run_lecture_pipeline.py\n"
        )

    fb_text = env_model_list("GEMINI_MODEL_FALLBACK_TEXT")
    fb_vision = env_model_list("GEMINI_MODEL_FALLBACK_VISION") or fb_text
    llm = Gemini(
        api_key=cfg.gemini_api_key,
        models=GeminiModels(text=cfg.gemini_model_text, vision=cfg.gemini_model_vision),
        fallback_text=fb_text,
        fallback_vision=fb_vision,
    )

    print("[1/8] style.json")
    build_style_json(transcript_text=transcript_text, out_path=style_path, llm=llm)

    print("[2/8] rasterize PDF -> slide_images/")
    slide_paths = rasterize_pdf_to_pngs(pdf_path=cfg.pdf_path, out_dir=slide_images_dir, dpi=200)

    print("[3/8] slide_description.json (chained)")
    describe_slides_chained(slide_image_paths=slide_paths, out_path=slide_description_path, llm=llm)

    print("[4/8] premise.json")
    build_premise(slide_description_path=slide_description_path, out_path=premise_path, llm=llm)

    print("[5/8] arc.json")
    build_arc(
        premise_path=premise_path,
        slide_description_path=slide_description_path,
        out_path=arc_path,
        llm=llm,
    )

    print("[6/8] slide_description_narration.json (chained)")
    build_narrations_chained(
        slide_image_paths=slide_paths,
        style_path=style_path,
        premise_path=premise_path,
        arc_path=arc_path,
        slide_description_path=slide_description_path,
        out_path=narration_path,
        llm=llm,
    )

    print("[7/8] TTS -> audio/*.mp3")
    synthesize_slide_mp3s(narration_path=narration_path, out_dir=audio_dir, voice=cfg.tts_voice)

    print("[8/8] video assembly (codegen -> run)")
    output_mp4 = project_dir / f"{cfg.pdf_path.stem}.mp4"
    assemble_script = generate_video_assembler_script(
        project_dir=project_dir,
        slide_images_dir=slide_images_dir,
        audio_dir=audio_dir,
        output_mp4_path=output_mp4,
        llm=llm,
    )
    try:
        _run_py(
            assemble_script,
            [
                "--slide_images_dir",
                str(slide_images_dir),
                "--audio_dir",
                str(audio_dir),
                "--output_mp4",
                str(output_mp4),
            ],
        )
    except Exception as e:
        print(f"[warn] codegen assembler failed, falling back. Error: {e}")
        fallback = cfg.repo_root / "lecture_agents" / "video_assembler_fallback.py"
        _run_py(
            fallback,
            [
                "--slide_images_dir",
                str(slide_images_dir),
                "--audio_dir",
                str(audio_dir),
                "--output_mp4",
                str(output_mp4),
            ],
        )

    print(f"[done] project: {project_dir}")


if __name__ == "__main__":
    main()
