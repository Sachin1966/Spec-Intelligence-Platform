"""OCR & Layout Parser Benchmark Harness (WS1)."""
from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import get_settings
from app.ingestion.ocr import get_ocr_adapter
from app.ingestion.parser import get_parser_adapter
from app.multimodal.image_renderer import render_pdf_pages


def normalized_edit_distance(pred: str, gold: str) -> float:
    if not gold:
        return 0.0 if not pred else 1.0
    m, n = len(pred), len(gold)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if pred[i - 1] == gold[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(dp[n] / max(m, n), 4)


def run_benchmark(pdf_path: Path, pages: List[int], systems: List[str], out_json: Path) -> Dict[str, Any]:
    settings = get_settings()
    rendered = render_pdf_pages(pdf_path, settings.page_images_dir, doc_id="ocr_bench", dpi=150, page_numbers=pages)
    results: List[Dict[str, Any]] = []

    for sys_name in systems:
        tracemalloc.start()
        t0 = time.perf_counter()
        status = "ok"
        error_msg = None
        elem_count = 0
        try:
            if sys_name in {"pymupdf", "docling", "marker"}:
                adapter = get_parser_adapter(sys_name)
                elems = adapter.parse_pages(pdf_path, doc_id="ocr_bench", revision="bench", page_numbers=pages)
                elem_count = len(elems)
            elif sys_name in {"tesseract", "unlimited_ocr"}:
                ocr = get_ocr_adapter(sys_name, tesseract_cmd=settings.tesseract_cmd)
                if not ocr.is_available():
                    status = "unavailable"
                    error_msg = f"{sys_name} backend unavailable in current environment"
                else:
                    img_list = [rendered[p] for p in pages if p in rendered]
                    elems = ocr.run_multi_page(img_list, doc_id="ocr_bench", revision="bench", start_page=pages[0])
                    elem_count = len(elems)
            else:
                status = "unknown_system"
        except Exception as exc:
            status = "error"
            error_msg = str(exc)

        elapsed_s = round(time.perf_counter() - t0, 4)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        results.append(
            {
                "system": sys_name,
                "pages": pages,
                "status": status,
                "element_count": elem_count,
                "total_seconds": elapsed_s,
                "seconds_per_page": round(elapsed_s / max(len(pages), 1), 4),
                "peak_ram_mb": round(peak_bytes / (1024 * 1024), 3),
                "error": error_msg,
            }
        )

    payload = {"pdf": str(pdf_path), "results": results}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Benchmark layout parsers and OCR backends.")
    p.add_argument("pdf", type=Path)
    p.add_argument("--pages", default="1,2,3", help="Comma-separated 1-indexed page numbers")
    p.add_argument("--systems", default="pymupdf,tesseract,unlimited_ocr")
    p.add_argument("--out", type=Path, default=Path("data/evaluation/ocr_benchmark.json"))
    args = p.parse_args()
    page_list = [int(x.strip()) for x in args.pages.split(",") if x.strip()]
    sys_list = [x.strip() for x in args.systems.split(",") if x.strip()]
    report = run_benchmark(args.pdf, page_list, sys_list, args.out)
    print(json.dumps(report, indent=2))
