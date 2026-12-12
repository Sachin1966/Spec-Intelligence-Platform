from __future__ import annotations

import re
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF

from app.schemas.elements import BoundingBox, DocumentElement, ElementType
from app.utils.logging import get_logger

logger = get_logger("ingestion.parser")

_SECTION_RE = re.compile(r"^(\d+(?:\.\d+){0,5})\s+([A-Z][^\n]{2,120})$")
_CAPTION_RE = re.compile(r"^(Table|Figure)\s+([A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*)[:.\s\-]+(.+)$", re.IGNORECASE)
_LIST_RE = re.compile(r"^(?:[•\-\*]|\d+[.)]|\([a-z0-9]+\))\s+", re.IGNORECASE)
_BOILERPLATE_RE = re.compile(
    r"(?:^Page\s+\d+\s+of\s+\d+$|^USB\s+.*Specification.*Page\s+\d+|Copyright\s+©)",
    re.IGNORECASE,
)


class BaseParserAdapter(ABC):
    """Abstract layout-aware PDF parser interface."""

    name: str = "base"

    @abstractmethod
    def parse_pages(
        self,
        pdf_path: Path,
        doc_id: str,
        revision: str,
        page_numbers: Optional[List[int]] = None,
    ) -> List[DocumentElement]:
        """Parse specified 1-indexed pages (or all pages if None) into DocumentElements."""


class PyMuPDFParserAdapter(BaseParserAdapter):
    """Fast layout-aware parser using PyMuPDF text blocks, font sizes, and reading order."""

    name = "pymupdf"

    def parse_pages(
        self,
        pdf_path: Path,
        doc_id: str,
        revision: str,
        page_numbers: Optional[List[int]] = None,
    ) -> List[DocumentElement]:
        elements: List[DocumentElement] = []
        current_section_num: Optional[str] = None
        current_section_title: Optional[str] = None
        current_heading_id: Optional[str] = None

        with fitz.open(pdf_path) as doc:
            target_pages = page_numbers if page_numbers is not None else list(range(1, doc.page_count + 1))
            for page_num in target_pages:
                if page_num < 1 or page_num > doc.page_count:
                    continue
                page = doc[page_num - 1]
                page_w = float(page.rect.width)
                page_h = float(page.rect.height)
                raw_dict = page.get_text("dict", sort=True)
                blocks = raw_dict.get("blocks", [])

                for block in blocks:
                    if block.get("type", 0) != 0:
                        continue
                    lines = block.get("lines", [])
                    if not lines:
                        continue

                    text_parts: List[str] = []
                    max_font = 0.0
                    is_bold = False
                    for line in lines:
                        spans = line.get("spans", [])
                        line_txt = "".join(s.get("text", "") for s in spans).strip()
                        if line_txt:
                            text_parts.append(line_txt)
                        for s in spans:
                            max_font = max(max_font, float(s.get("size", 0.0)))
                            if s.get("flags", 0) & 16:
                                is_bold = True

                    text = "\n".join(text_parts).strip()
                    if not text:
                        continue

                    x0, y0, x1, y1 = block.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    bbox = BoundingBox(
                        x0=float(x0),
                        y0=float(y0),
                        x1=float(x1),
                        y1=float(y1),
                        page_width=page_w,
                        page_height=page_h,
                    )

                    elem_type, sec_num, sec_title = self._classify_block(
                        text=text,
                        y0=y0,
                        y1=y1,
                        page_h=page_h,
                        max_font=max_font,
                        is_bold=is_bold,
                    )

                    if elem_type == ElementType.HEADING and sec_num:
                        current_section_num = sec_num
                        current_section_title = sec_title

                    element_id = f"{doc_id}_p{page_num}_{uuid.uuid4().hex[:8]}"
                    parent_id = current_heading_id if elem_type != ElementType.HEADING else None

                    elem = DocumentElement(
                        element_id=element_id,
                        doc_id=doc_id,
                        document_revision=revision,
                        element_type=elem_type,
                        section_number=current_section_num,
                        section_title=current_section_title,
                        page=page_num,
                        bbox=bbox,
                        text=text,
                        extraction_method=self.name,
                        confidence=0.95,
                        parent_element_id=parent_id,
                        metadata={"max_font_size": round(max_font, 2), "is_bold": is_bold},
                    )
                    if elem_type == ElementType.HEADING:
                        current_heading_id = element_id
                    elements.append(elem)

        return elements

    @staticmethod
    def _classify_block(
        text: str,
        y0: float,
        y1: float,
        page_h: float,
        max_font: float,
        is_bold: bool,
    ) -> Tuple[ElementType, Optional[str], Optional[str]]:
        if page_h > 0:
            if y1 < page_h * 0.06 and (_BOILERPLATE_RE.search(text) or len(text) < 120):
                return ElementType.HEADER, None, None
            if y0 > page_h * 0.93 and (_BOILERPLATE_RE.search(text) or len(text) < 120):
                return ElementType.FOOTER, None, None

        first_line = text.splitlines()[0].strip()
        sec_match = _SECTION_RE.match(first_line)
        if sec_match and (max_font >= 10.5 or is_bold or len(text.splitlines()) == 1):
            return ElementType.HEADING, sec_match.group(1), sec_match.group(2).strip()

        if _CAPTION_RE.match(first_line):
            return ElementType.CAPTION, None, None

        if _LIST_RE.match(first_line):
            return ElementType.LIST_ITEM, None, None

        if max_font >= 13.5 and len(text) < 140:
            return ElementType.HEADING, None, text

        return ElementType.PARAGRAPH, None, None


class DoclingParserAdapter(BaseParserAdapter):
    """Optional Docling layout parser adapter (falls back cleanly if docling is not installed)."""

    name = "docling"

    def parse_pages(
        self,
        pdf_path: Path,
        doc_id: str,
        revision: str,
        page_numbers: Optional[List[int]] = None,
    ) -> List[DocumentElement]:
        try:
            from docling.document_converter import DocumentConverter  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Docling is not installed in this environment. Install `docling` to use DoclingParserAdapter.") from exc

        converter = DocumentConverter()
        result = converter.convert(str(pdf_path))
        elements: List[DocumentElement] = []
        for idx, item in enumerate(result.document.texts):
            prov = item.prov[0] if getattr(item, "prov", None) else None
            page_num = int(prov.page_no) if prov else 1
            if page_numbers is not None and page_num not in page_numbers:
                continue
            bbox = None
            if prov and getattr(prov, "bbox", None):
                b = prov.bbox
                bbox = BoundingBox(x0=float(b.l), y0=float(b.t), x1=float(b.r), y1=float(b.b))
            elements.append(
                DocumentElement(
                    element_id=f"{doc_id}_docling_{idx}",
                    doc_id=doc_id,
                    document_revision=revision,
                    element_type=ElementType.PARAGRAPH,
                    page=page_num,
                    bbox=bbox,
                    text=str(item.text),
                    extraction_method=self.name,
                    confidence=0.92,
                )
            )
        return elements


class MarkerParserAdapter(BaseParserAdapter):
    """Optional Marker PDF parser adapter."""

    name = "marker"

    def parse_pages(
        self,
        pdf_path: Path,
        doc_id: str,
        revision: str,
        page_numbers: Optional[List[int]] = None,
    ) -> List[DocumentElement]:
        try:
            import marker  # type: ignore  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Marker is not installed in this environment. Install `marker-pdf` to use MarkerParserAdapter.") from exc
        raise NotImplementedError("Marker conversion hook ready for marker-pdf >= 1.0")


def get_parser_adapter(name: str) -> BaseParserAdapter:
    adapters: Dict[str, BaseParserAdapter] = {
        "pymupdf": PyMuPDFParserAdapter(),
        "docling": DoclingParserAdapter(),
        "marker": MarkerParserAdapter(),
    }
    key = name.lower().strip()
    if key not in adapters:
        raise ValueError(f"Unknown parser adapter '{name}'. Available: {list(adapters.keys())}")
    return adapters[key]
