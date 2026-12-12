from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ElementType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    FIGURE = "figure"
    CAPTION = "caption"
    HEADER = "header"
    FOOTER = "footer"
    EQUATION = "equation"
    UNKNOWN = "unknown"


class BoundingBox(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float
    page_width: Optional[float] = None
    page_height: Optional[float] = None

    def to_compact_str(self) -> str:
        return f"bbox({self.x0:.1f},{self.y0:.1f},{self.x1:.1f},{self.y1:.1f})"


class DocumentElement(BaseModel):
    """Canonical structured element schema exported as JSONL."""

    element_id: str
    doc_id: str
    document_revision: str
    element_type: ElementType
    section_number: Optional[str] = None
    section_title: Optional[str] = None
    page: int
    bbox: Optional[BoundingBox] = None
    text: str = ""
    extraction_method: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    parent_element_id: Optional[str] = None
    image_path: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class StitchedTable(BaseModel):
    table_id: str
    doc_id: str
    document_revision: str
    table_number: Optional[str] = None
    caption: Optional[str] = None
    section_number: Optional[str] = None
    start_page: int
    end_page: int
    pages: List[int] = Field(default_factory=list)
    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)
    markdown: str
    element_ids: List[str] = Field(default_factory=list)
    extraction_method: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class StateTransition(BaseModel):
    from_state: str
    to_state: str
    trigger: Optional[str] = None
    condition: Optional[str] = None
    actions: List[str] = Field(default_factory=list)


class StructuredFigure(BaseModel):
    figure_id: str
    doc_id: str
    document_revision: str
    figure_number: Optional[str] = None
    caption: Optional[str] = None
    figure_type: str = "diagram"  # state_machine | timing | protocol | connector | architecture | diagram
    section_number: Optional[str] = None
    page: int
    bbox: Optional[BoundingBox] = None
    image_path: str
    description: str = ""
    states: List[str] = Field(default_factory=list)
    transitions: List[StateTransition] = Field(default_factory=list)
    signals: List[str] = Field(default_factory=list)
    events: List[str] = Field(default_factory=list)
    timers: List[str] = Field(default_factory=list)
    structured_json: Dict[str, Any] = Field(default_factory=dict)
    validated: bool = False
    extraction_method: str = "vlm"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
