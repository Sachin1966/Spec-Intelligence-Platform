from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import get_settings
from app.database.session import init_db
from app.knowledge_graph.entity_resolution import EntityResolver
from app.knowledge_graph.extractor import KnowledgeGraphExtractor
from app.knowledge_graph.graph_query import execute_graph_query
from app.knowledge_graph.graph_store import NetworkXGraphStore
from app.knowledge_graph.ontology import validate_edge
from app.main import app
from app.schemas.elements import DocumentElement, ElementType, StateTransition, StructuredFigure
from app.schemas.kg import GraphQueryRequest, KGEdge, KGNode, NodeType, Provenance, RelationType


def test_ontology_and_entity_resolution():
    assert validate_edge(NodeType.STATE, RelationType.TRANSITIONS_TO, NodeType.STATE) is True
    assert validate_edge(NodeType.STATE, RelationType.TRANSITIONS_TO, NodeType.TIMER) is False

    resolver = EntityResolver()
    id1, name1 = resolver.resolve_or_register("Source Capabilities message", NodeType.MESSAGE)
    id2, name2 = resolver.resolve_or_register("Source_Capabilities", NodeType.MESSAGE)
    assert id1 == id2
    assert name1 == "Source_Capabilities"
    assert len(resolver.merge_log) >= 1


def test_kg_extraction_cross_doc_and_persistence(tmp_path: Path):
    elements = [
        DocumentElement(
            element_id="pd_e1",
            doc_id="USB_PD",
            document_revision="R3.2 V1.2",
            element_type=ElementType.PARAGRAPH,
            section_number="6.4.1",
            section_title="Protocol Timers",
            page=120,
            text="In PE_SRC_Send_Capabilities, the Source starts tSenderResponse when waiting for Request.",
            extraction_method="pymupdf",
        ),
        DocumentElement(
            element_id="cts_e1",
            doc_id="USB_PD_CTS",
            document_revision="Q3 2026",
            element_type=ElementType.PARAGRAPH,
            section_number="4.2",
            section_title="Source Protocol Tests",
            page=45,
            text="TEST.PD.PROT.SRC.3 verifies tSenderResponse after Request. See Section 99.99.9.",
            extraction_method="pymupdf",
        ),
    ]
    figures = [
        StructuredFigure(
            figure_id="fig_1",
            doc_id="USB_PD",
            document_revision="R3.2 V1.2",
            page=121,
            image_path="fig_1.png",
            transitions=[
                StateTransition(
                    from_state="PE_SRC_Send_Capabilities",
                    to_state="PE_SRC_Evaluate_Capability",
                    trigger="Request",
                )
            ],
            confidence=0.9,
        )
    ]

    extractor = KnowledgeGraphExtractor()
    nodes, edges = extractor.extract_from_elements(elements, figures)

    store = NetworkXGraphStore()
    for n in nodes:
        store.add_node(n)
    for e in edges:
        store.add_edge(e)

    # Inject an invalid edge to confirm ontology enforcement
    bad_prov = Provenance(
        doc_id="USB_PD", revision="R3.2 V1.2", page=1, element_id="x", extraction_method="llm", confidence=0.5
    )
    ok = store.add_edge(
        KGEdge(
            edge_id="bad_edge",
            source_id="State:PE_SRC_Send_Capabilities",
            target_id="Timer:tSenderResponse",
            relation_type=RelationType.TRANSITIONS_TO,
            provenance=bad_prov,
        )
    )
    assert ok is False
    assert len(store.rejected_edges) == 1

    stale_count = store.flag_stale_references()
    assert stale_count >= 1

    # Multi-hop query: TEST.PD.PROT.SRC.3 -> tSenderResponse
    res = execute_graph_query(
        store,
        GraphQueryRequest(entity_name="TEST.PD.PROT.SRC.3", target_entity="tSenderResponse", max_hops=2),
    )
    assert res.total_nodes_matched >= 2
    assert len(res.paths) >= 1

    # Save & reload
    store.save(tmp_path / "kg")
    assert (tmp_path / "kg" / "knowledge_graph.graphml").exists()
    reloaded = NetworkXGraphStore()
    assert reloaded.load(tmp_path / "kg") is True
    assert reloaded.stats()["total_nodes"] == store.stats()["total_nodes"]


def test_graph_api_endpoints():
    init_db()
    settings = get_settings()
    store = NetworkXGraphStore()
    prov = Provenance(
        doc_id="USB_PD", revision="R3.2 V1.2", section="6.4.1", page=120, element_id="e1", extraction_method="rule"
    )
    store.add_node(KGNode(node_id="Timer:tSenderResponse", canonical_name="tSenderResponse", node_type=NodeType.TIMER, provenance=[prov]))
    store.save(settings.graph_dir)

    with TestClient(app) as client:
        r_ent = client.get("/api/graph/entities", params={"q": "tSenderResponse"})
        assert r_ent.status_code == 200
        assert len(r_ent.json()) == 1

        r_stats = client.get("/api/graph/stats")
        assert r_stats.status_code == 200
        assert r_stats.json()["total_nodes"] >= 1

        r_q = client.get("/api/graph/query", params={"entity_name": "tSenderResponse"})
        assert r_q.status_code == 200
        assert r_q.json()["total_nodes_matched"] >= 1
