from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import fitz  # PyMuPDF

from app.utils.logging import get_logger

logger = get_logger("multimodal.image_renderer")


def render_pdf_pages(
    pdf_path: Path,
    output_dir: Path,
    doc_id: str,
    dpi: int = 150,
    page_numbers: Optional[List[int]] = None,
) -> Dict[int, Path]:
    """Render PDF pages as PNG images at configurable DPI (default 150 DPI)."""
    doc_dir = output_dir / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    rendered: Dict[int, Path] = {}
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    with fitz.open(pdf_path) as doc:
        targets = page_numbers if page_numbers is not None else list(range(1, doc.page_count + 1))
        for page_num in targets:
            if page_num < 1 or page_num > doc.page_count:
                continue
            out_path = doc_dir / f"page_{page_num:04d}.png"
            if not out_path.exists():
                pix = doc[page_num - 1].get_pixmap(matrix=matrix, alpha=False)
                pix.save(str(out_path))
            rendered[page_num] = out_path

    return rendered
