from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    repo_root: Path
    pdf_path: Path
    transcript_docx_path: Path

    gemini_api_key: str | None
    gemini_model_text: str
    gemini_model_vision: str

    tts_voice: str

    @property
    def projects_dir(self) -> Path:
        return self.repo_root / "projects"
