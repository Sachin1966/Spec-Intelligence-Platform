from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF

from app.schemas.elements import BoundingBox, DocumentElement, ElementType, StitchedTable
from app.utils.logging import get_logger

logger = get_logger("ingestion.tables")

_TABLE_CAPTION_RE = re.compile(r"Table\s+([A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*)[:.\s\-]*(.*)", re.IGNORECASE)


def _clean_cell(val: Optional[str]) -> str:
    if not val:
        return ""
    return re.sub(r"\s+", " ", str(val)).strip()


def table_to_markdown(headers: List[str], rows: List[List[str]]) -> str:
    if not headers and not rows:
        return ""
    cols = headers if headers else [f"Col {i + 1}" for i in range(len(rows[0]))]
    num_cols = len(cols)

    def _fmt_row(r: List[str]) -> str:
        padded = (r + [""] * num_cols)[:num_cols]
        escaped = [c.replace("|", "\\|") for c in padded]
        return "| " + " | ".join(escaped) + " |"

    lines = [_fmt_row(cols), "| " + " | ".join(["---"] * num_cols) + " |"]
    for row in rows:
        lines.append(_fmt_row(row))
    return "\n".join(lines)


def extract_raw_tables(
    pdf_path: Path,
    doc_id: str,
    revision: str,
    page_numbers: Optional[List[int]] = None,
) -> List[Dict[str, object]]:
    """Extract per-page tables using PyMuPDF find_tables()."""
    raw_tables: List[Dict[str, object]] = []
    with fitz.open(pdf_path) as doc:
        targets = page_numbers if page_numbers is not None else list(range(1, doc.page_count + 1))
        for page_num in targets:
            if page_num < 1 or page_num > doc.page_count:
                continue
            page = doc[page_num - 1]
            page_w, page_h = float(page.rect.width), float(page.rect.height)
            try:
                finder = page.find_tables()
                tables = finder.tables if finder else []
            except Exception as exc:
                logger.warning("Table detection failed on %s p.%d: %s", doc_id, page_num, exc)
                tables = []

            # Gather nearby text blocks to associate captions
            text_blocks = page.get_text("blocks")
            for idx, tbl in enumerate(tables):
                extracted = tbl.extract()
                if not extracted or len(extracted) < 1:
                    continue
                cleaned = [[_clean_cell(c) for c in row] for row in extracted]
                # Skip trivial 1x1 noise
                if len(cleaned) == 1 and len(cleaned[0]) <= 1:
                    continue

                headers = cleaned[0]
                rows = cleaned[1:]
                x0, y0, x1, y1 = tbl.bbox
                bbox = BoundingBox(
                    x0=float(x0),
                    y0=float(y0),
                    x1=float(x1),
                    y1=float(y1),
                    page_width=page_w,
                    page_height=page_h,
                )

                caption, table_num = _find_nearest_caption(text_blocks, y0, y1)
                raw_tables.append(
                    {
                        "page": page_num,
                        "index_on_page": idx,
                        "bbox": bbox,
                        "headers": headers,
                        "rows": rows,
                        "caption": caption,
                        "table_number": table_num,
                    }
                )
    return raw_tables


def _find_nearest_caption(
    text_blocks: List[tuple],
    tbl_y0: float,
    tbl_y1: float,
) -> Tuple[Optional[str], Optional[str]]:
    best_caption: Optional[str] = None
    best_num: Optional[str] = None
    best_dist = 90.0  # pts above or below table
    for blk in text_blocks:
        if len(blk) < 5:
            continue
        bx0, by0, bx1, by1, btext = blk[:5]
        txt = _clean_cell(btext)
        m = _TABLE_CAPTION_RE.match(txt)
        if not m:
            continue
        dist = min(abs(tbl_y0 - by1), abs(by0 - tbl_y1))
        if dist <= best_dist:
            best_dist = dist
            best_caption = txt
            best_num = m.group(1)
    return best_caption, best_num


def stitch_tables(
    raw_tables: List[Dict[str, object]],
    doc_id: str,
    revision: str,
    extraction_method: str = "pymupdf_tables",
) -> Tuple[List[StitchedTable], List[DocumentElement]]:
    """
    Merge tables that continue across consecutive pages into single logical StitchedTables,
    returning both StitchedTable records and atomic DocumentElement records.
    """
    if not raw_tables:
        return [], []

    stitched: List[StitchedTable] = []
    current: Optional[Dict[str, object]] = None

    for tbl in raw_tables:
        page = int(tbl["page"])
        headers: List[str] = list(tbl["headers"])
        rows: List[List[str]] = list(tbl["rows"])
        caption: Optional[str] = tbl.get("caption")  # type: ignore
        table_num: Optional[str] = tbl.get("table_number")  # type: ignore

        is_continuation = False
        if current is not None:
            prev_end = int(current["end_page"])
            prev_headers: List[str] = list(current["headers"])
            same_col_count = len(headers) == len(prev_headers) and len(headers) > 0
            repeated_header = [h.lower() for h in headers] == [h.lower() for h in prev_headers]
            continued_caption = bool(caption and "continued" in caption.lower())
            same_table_num = bool(table_num and current.get("table_number") == table_num)

            if page == prev_end + 1 and same_col_count and (repeated_header or continued_caption or same_table_num or caption is None):
                is_continuation = True

        if is_continuation and current is not None:
            current["end_page"] = page
            current["pages"].append(page)  # type: ignore
            # Drop repeated header row when stitching
            if [h.lower() for h in headers] == [h.lower() for h in current["headers"]]:
                current["rows"].extend(rows)  # type: ignore
            else:
                current["rows"].append(headers)  # type: ignore
                current["rows"].extend(rows)  # type: ignore
        else:
            if current is not None:
                stitched.append(_finalize_stitched_table(current, doc_id, revision, extraction_method))
            current = {
                "table_id": f"{doc_id}_tbl_{uuid.uuid4().hex[:8]}",
                "table_number": table_num,
                "caption": caption,
                "start_page": page,
                "end_page": page,
                "pages": [page],
                "headers": headers,
                "rows": list(rows),
                "bbox": tbl["bbox"],
            }

    if current is not None:
        stitched.append(_finalize_stitched_table(current, doc_id, revision, extraction_method))

    table_elements: List[DocumentElement] = []
    for st in stitched:
        elem_id = f"{st.table_id}_el"
        st.element_ids.append(elem_id)
        prefix = f"Table {st.table_number}: {st.caption}\n" if st.caption else (f"Table {st.table_number}\n" if st.table_number else "")
        table_elements.append(
            DocumentElement(
                element_id=elem_id,
                doc_id=doc_id,
                document_revision=revision,
                element_type=ElementType.TABLE,
                section_number=st.section_number,
                page=st.start_page,
                text=f"{prefix}{st.markdown}".strip(),
                extraction_method=extraction_method,
                confidence=st.confidence,
                metadata={
                    "table_id": st.table_id,
                    "table_number": st.table_number,
                    "caption": st.caption,
                    "start_page": st.start_page,
                    "end_page": st.end_page,
                    "pages": st.pages,
                    "row_count": len(st.rows),
                    "col_count": len(st.headers),
                },
            )
        )

    return stitched, table_elements


def _finalize_stitched_table(
    raw: Dict[str, object],
    doc_id: str,
    revision: str,
    extraction_method: str,
) -> StitchedTable:
    headers: List[str] = list(raw["headers"])  # type: ignore
    rows: List[List[str]] = list(raw["rows"])  # type: ignore
    md = table_to_markdown(headers, rows)
    return StitchedTable(
        table_id=str(raw["table_id"]),
        doc_id=doc_id,
        document_revision=revision,
        table_number=raw.get("table_number"),  # type: ignore
        caption=raw.get("caption"),  # type: ignore
        start_page=int(raw["start_page"]),  # type: ignore
        end_page=int(raw["end_page"]),  # type: ignore
        pages=list(raw["pages"]),  # type: ignore
        headers=headers,
        rows=rows,
        markdown=md,
        extraction_method=extraction_method,
        confidence=0.92,
    )
