from __future__ import annotations

import logging

from fastapi.testclient import TestClient

from app.config import get_settings
from app.database.session import init_db
from app.main import app
from app.schemas import (
    BoundingBox,
    Citation,
    DocumentElement,
    ElementType,
    KGEdge,
    KGNode,
    NodeType,
    Provenance,
    RelationType,
)
from app.utils.logging import configure_logging, get_logger, set_trace_id, track_execution


def test_settings_and_directories():
    settings = get_settings()
    settings.ensure_directories()
    assert settings.raw_dir.exists()
    assert settings.processed_dir.exists()
    assert settings.graph_dir.exists()


def test_schemas_and_citation_format():
    bbox = BoundingBox(x0=10.0, y0=20.0, x1=300.0, y1=120.0)
    elem = DocumentElement(
        element_id="el_001",
        doc_id="USB_PD",
        document_revision="R3.2 V1.2",
        element_type=ElementType.PARAGRAPH,
        section_number="6.4.1",
        section_title="Request Message",
        page=120,
        bbox=bbox,
        text="The Source shall respond within tSenderResponse.",
        extraction_method="pymupdf",
        confidence=0.98,
    )
    assert elem.page == 120

    cit = Citation(
        doc_id="USB_PD",
        revision="R3.2 V1.2",
        section="6.4.1",
        page=120,
        region=bbox.to_compact_str(),
        element_id="el_001",
    )
    assert cit.format_tag() == "[USB_PD | R3.2 V1.2 | Section 6.4.1 | Page 120 | bbox(10.0,20.0,300.0,120.0)]"

    prov = Provenance(
        doc_id="USB_PD",
        revision="R3.2 V1.2",
        section="6.6.2",
        page=155,
        element_id="el_042",
        extraction_method="rule",
        confidence=1.0,
    )
    node = KGNode(node_id="timer:tSenderResponse", canonical_name="tSenderResponse", node_type=NodeType.TIMER, provenance=[prov])
    edge = KGEdge(
        edge_id="e_1",
        source_id="state:PE_SRC_Send_Capabilities",
        target_id=node.node_id,
        relation_type=RelationType.STARTS_TIMER,
        provenance=prov,
    )
    assert edge.relation_type == RelationType.STARTS_TIMER


def test_logging_and_execution_tracker():
    configure_logging(level="INFO", fmt="json")
    tid = set_trace_id("test-trace-1")
    assert tid == "test-trace-1"
    logger = get_logger("test")
    with track_execution(logger, "unit_op", sample=1) as stats:
        _ = sum(range(100))
    assert "duration_ms" in stats
    assert stats["duration_ms"] >= 0


def test_health_endpoint():
    init_db()
    with TestClient(app) as client:
        resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["app_name"] == "Spec Intelligence"
    assert "stats" in body
    assert body["stats"]["documents"] >= 0
