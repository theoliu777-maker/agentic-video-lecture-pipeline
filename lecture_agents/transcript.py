from __future__ import annotations

from pathlib import Path

from docx import Document


def docx_to_text(path: Path) -> str:
    doc = Document(str(path))
    parts: list[str] = []
    for p in doc.paragraphs:
        t = (p.text or "").strip()
        if t:
            parts.append(t)
    return "\n".join(parts).strip() + "\n"
