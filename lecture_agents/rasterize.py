from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF

from .io_utils import ensure_dir


def rasterize_pdf_to_pngs(*, pdf_path: Path, out_dir: Path, dpi: int = 200) -> list[Path]:
    ensure_dir(out_dir)
    doc = fitz.open(str(pdf_path))
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    out_paths: list[Path] = []
    for i in range(doc.page_count):
        page = doc.load_page(i)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        out_path = out_dir / f"slide_{i+1:03d}.png"
        pix.save(str(out_path))
        out_paths.append(out_path)
    return out_paths
