from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF

from app.multimodal.vlm import BaseVLMAdapter, get_vlm_adapter
from app.schemas.elements import (
    BoundingBox,
    DocumentElement,
    ElementType,
    StateTransition,
    StructuredFigure,
)
from app.utils.logging import get_logger

logger = get_logger("ingestion.figures")

_FIG_CAPTION_RE = re.compile(r"Figure\s+([A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*)[:.\s\-]*(.*)", re.IGNORECASE)

_VLM_FIGURE_PROMPT = (
    "You are analyzing an engineering specification diagram. "
    "Return JSON with keys: description (concise technical summary), "
    "figure_type (state_machine | timing | protocol | connector | architecture | diagram), "
    "states (list of state names), "
    "transitions (list of {from_state, to_state, trigger, condition, actions}), "
    "signals (list of signal names), events (list of events), timers (list of timer names)."
)


def _infer_figure_type(caption: Optional[str]) -> str:
    if not caption:
        return "diagram"
    low = caption.lower()
    if "state" in low or "policy engine" in low or "connection" in low:
        return "state_machine"
    if "timing" in low or "waveform" in low:
        return "timing"
    if "connector" in low or "pin" in low or "receptacle" in low:
        return "connector"
    if "protocol" in low or "sequence" in low:
        return "protocol"
    return "diagram"


def extract_and_structure_figures(
    pdf_path: Path,
    figures_dir: Path,
    doc_id: str,
    revision: str,
    vlm: Optional[BaseVLMAdapter] = None,
    page_numbers: Optional[List[int]] = None,
    dpi: int = 150,
) -> Tuple[List[StructuredFigure], List[DocumentElement]]:
    """
    Detect embedded raster images and captioned vector-diagram regions, crop them to PNG,
    and optionally run VLM structuring.
    """
    vlm = vlm or get_vlm_adapter()
    doc_fig_dir = figures_dir / doc_id
    doc_fig_dir.mkdir(parents=True, exist_ok=True)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    figures: List[StructuredFigure] = []
    elements: List[DocumentElement] = []

    with fitz.open(pdf_path) as doc:
        targets = page_numbers if page_numbers is not None else list(range(1, doc.page_count + 1))
        for page_num in targets:
            if page_num < 1 or page_num > doc.page_count:
                continue
            page = doc[page_num - 1]
            page_w, page_h = float(page.rect.width), float(page.rect.height)
            text_blocks = page.get_text("blocks")

            # Candidate regions: embedded images + figure-captioned regions
            seen_boxes: List[fitz.Rect] = []

            for img_info in page.get_image_info(xrefs=True):
                rect = fitz.Rect(img_info["bbox"])
                if rect.width < 40 or rect.height < 40:
                    continue
                seen_boxes.append(rect)

            # Also detect vector-graphics figure captions (e.g. USB PD/Type-C state diagrams)
            for blk in text_blocks:
                if len(blk) < 5:
                    continue
                bx0, by0, bx1, by1, btext = blk[:5]
                txt = re.sub(r"\s+", " ", str(btext)).strip()
                if _FIG_CAPTION_RE.match(txt):
                    # Check if an image rect already covers above this caption
                    already_covered = any(abs(r.y1 - by0) < 80 for r in seen_boxes)
                    if not already_covered and by0 > 60:
                        fig_rect = fitz.Rect(40.0, max(40.0, by0 - 260.0), page_w - 40.0, by0 - 4.0)
                        seen_boxes.append(fig_rect)

            for idx, rect in enumerate(seen_boxes):
                fig_id = f"{doc_id}_fig_p{page_num}_{idx}_{uuid.uuid4().hex[:6]}"
                crop_path = doc_fig_dir / f"{fig_id}.png"
                pix = page.get_pixmap(matrix=matrix, clip=rect, alpha=False)
                pix.save(str(crop_path))

                caption, fig_num = _find_figure_caption(text_blocks, rect.y0, rect.y1)
                vlm_res = vlm.analyze_image(crop_path, _VLM_FIGURE_PROMPT)
                sjson: Dict[str, object] = vlm_res.get("structured_json") or {}  # type: ignore

                transitions: List[StateTransition] = []
                for tr in sjson.get("transitions", []) if isinstance(sjson.get("transitions"), list) else []:
                    if isinstance(tr, dict) and tr.get("from_state") and tr.get("to_state"):
                        transitions.append(
                            StateTransition(
                                from_state=str(tr["from_state"]),
                                to_state=str(tr["to_state"]),
                                trigger=tr.get("trigger"),
                                condition=tr.get("condition"),
                                actions=list(tr.get("actions", [])),
                            )
                        )

                fig_type = str(sjson.get("figure_type") or _infer_figure_type(caption))
                desc = str(vlm_res.get("description") or (caption or f"Figure on page {page_num}"))
                bbox = BoundingBox(
                    x0=float(rect.x0),
                    y0=float(rect.y0),
                    x1=float(rect.x1),
                    y1=float(rect.y1),
                    page_width=page_w,
                    page_height=page_h,
                )

                sf = StructuredFigure(
                    figure_id=fig_id,
                    doc_id=doc_id,
                    document_revision=revision,
                    figure_number=fig_num,
                    caption=caption,
                    figure_type=fig_type,
                    page=page_num,
                    bbox=bbox,
                    image_path=str(crop_path),
                    description=desc,
                    states=list(sjson.get("states", [])) if isinstance(sjson.get("states"), list) else [],
                    transitions=transitions,
                    signals=list(sjson.get("signals", [])) if isinstance(sjson.get("signals"), list) else [],
                    events=list(sjson.get("events", [])) if isinstance(sjson.get("events"), list) else [],
                    timers=list(sjson.get("timers", [])) if isinstance(sjson.get("timers"), list) else [],
                    structured_json=sjson,
                    validated=False,
                    extraction_method=vlm.name,
                    confidence=float(vlm_res.get("confidence", 0.0)),
                )
                figures.append(sf)

                elements.append(
                    DocumentElement(
                        element_id=f"{fig_id}_el",
                        doc_id=doc_id,
                        document_revision=revision,
                        element_type=ElementType.FIGURE,
                        page=page_num,
                        bbox=bbox,
                        text=f"{caption or ''}\n{desc}".strip(),
                        extraction_method=vlm.name,
                        confidence=sf.confidence,
                        image_path=str(crop_path),
                        metadata={
                            "figure_id": fig_id,
                            "figure_number": fig_num,
                            "figure_type": fig_type,
                            "caption": caption,
                            "validated": False,
                        },
                    )
                )

    return figures, elements


def _find_figure_caption(
    text_blocks: List[tuple],
    fig_y0: float,
    fig_y1: float,
) -> Tuple[Optional[str], Optional[str]]:
    best_cap: Optional[str] = None
    best_num: Optional[str] = None
    best_dist = 90.0
    for blk in text_blocks:
        if len(blk) < 5:
            continue
        bx0, by0, bx1, by1, btext = blk[:5]
        txt = re.sub(r"\s+", " ", str(btext)).strip()
        m = _FIG_CAPTION_RE.match(txt)
        if not m:
            continue
        dist = min(abs(by0 - fig_y1), abs(fig_y0 - by1))
        if dist <= best_dist:
            best_dist = dist
            best_cap = txt
            best_num = m.group(1)
    return best_cap, best_num
