from __future__ import annotations

from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.models import DocumentORM
from app.ingestion.pipeline import read_elements_jsonl
from app.schemas.agent import Citation
from app.schemas.elements import DocumentElement


class CitationVerifier:
    """
    Verifies every citation against actual registered documents and extracted elements:
    - Document exists in SQLite
    - Revision matches
    - Page exists within page_count
    - Referenced element_id or snippet text exists on that page
    """

    def __init__(self, db: Session, settings: Optional[Settings] = None) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self._element_cache: Dict[str, List[DocumentElement]] = {}

    def _get_elements(self, doc_id: str) -> List[DocumentElement]:
        if doc_id not in self._element_cache:
            path = self.settings.processed_dir / doc_id / "elements.jsonl"
            self._element_cache[doc_id] = read_elements_jsonl(path)
        return self._element_cache[doc_id]

    def verify_citation(self, citation: Citation) -> Citation:
        doc = self.db.get(DocumentORM, citation.doc_id)
        if doc is None:
            return citation.model_copy(update={"verified": False})

        if citation.revision and doc.document_revision != "unknown" and citation.revision != doc.document_revision:
            return citation.model_copy(update={"verified": False})

        if citation.page < 1 or citation.page > doc.page_count:
            return citation.model_copy(update={"verified": False})

        elements = self._get_elements(citation.doc_id)
        if not elements:
            # Document exists and page is in range; if elements.jsonl is absent, cannot verify region
            return citation.model_copy(update={"verified": False})

        page_elems = [e for e in elements if e.page == citation.page]
        if not page_elems:
            return citation.model_copy(update={"verified": False})

        if citation.element_id:
            matched = any(e.element_id == citation.element_id for e in page_elems)
            return citation.model_copy(update={"verified": matched})

        if citation.snippet:
            snip_low = citation.snippet[:60].lower().strip()
            matched = any(snip_low in e.text.lower() for e in page_elems)
            return citation.model_copy(update={"verified": matched})

        return citation.model_copy(update={"verified": True})

    def verify_all(self, citations: List[Citation]) -> List[Citation]:
        return [self.verify_citation(c) for c in citations]
