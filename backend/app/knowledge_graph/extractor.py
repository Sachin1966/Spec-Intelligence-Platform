from __future__ import annotations

import re
import uuid
from typing import Dict, List, Optional, Tuple

from app.knowledge_graph.entity_resolution import EntityResolver
from app.schemas.elements import DocumentElement, ElementType, StructuredFigure
from app.schemas.kg import KGEdge, KGNode, NodeType, Provenance, RelationType

_TIMER_RE = re.compile(r"\b(t[A-Z][A-Za-z0-9_]{2,40})\b")
_COUNTER_RE = re.compile(r"\b(n[A-Z][A-Za-z0-9_]{2,40})\b")
_STATE_RE = re.compile(
    r"\b((?:PE|PRL)_[A-Za-z0-9_]{2,50}|(?:Unattached|AttachWait|Attached|Try|TryWait|ErrorRecovery)\.(?:SRC|SNK|DRP))\b"
)
_TEST_ID_RE = re.compile(
    r"\b(TEST\.[A-Z0-9]+(?:\.[A-Z0-9]+){1,5}(?:#\d+)?|TD(?:\.| )\d+(?:\.\d+){1,4}(?:\.[A-Z]\.\d+)?|COMMON\.CHECK\.[A-Z0-9.]+|(?:PTX|MPP)\.[A-Z0-9.]+)\b"
)
_SIGNAL_RE = re.compile(r"\b(CC1|CC2|VBUS|VCONN|Rp|Rd|Ra)\b")
_SECTION_REF_RE = re.compile(r"\bSection\s+(\d+(?:\.\d+){1,5})\b", re.IGNORECASE)
_KNOWN_MESSAGES = [
    "Source_Capabilities",
    "Source Capabilities",
    "Request",
    "Accept",
    "Reject",
    "PS_RDY",
    "GoodCRC",
    "Get_Source_Cap",
    "Enter_USB",
    "Soft_Reset",
    "Hard_Reset",
    "Control Error",
    "Signal Strength",
    "End Power Transfer",
]
_MSG_RE = re.compile(r"\b(" + "|".join(re.escape(m) for m in _KNOWN_MESSAGES) + r")\b")


class KnowledgeGraphExtractor:
    """
    Two-pass KG extractor:
      Pass 1: Deterministic regex & table/section structure extraction.
      Pass 2: Structured figure (VLM) state-machine & timing extraction.
    """

    def __init__(self, resolver: Optional[EntityResolver] = None) -> None:
        self.resolver = resolver or EntityResolver()

    def extract_from_elements(
        self,
        elements: List[DocumentElement],
        figures: Optional[List[StructuredFigure]] = None,
    ) -> Tuple[List[KGNode], List[KGEdge]]:
        nodes: Dict[str, KGNode] = {}
        edges: List[KGEdge] = []

        def _ensure_node(raw_name: str, ntype: NodeType, prov: Provenance, props: Optional[Dict[str, object]] = None) -> KGNode:
            cid, cname = self.resolver.resolve_or_register(raw_name, ntype, confidence=prov.confidence)
            if cid not in nodes:
                nodes[cid] = KGNode(
                    node_id=cid,
                    canonical_name=cname,
                    node_type=ntype,
                    aliases=[raw_name] if raw_name != cname else [],
                    properties=props or {},
                    provenance=[prov],
                )
            else:
                if raw_name != cname and raw_name not in nodes[cid].aliases:
                    nodes[cid].aliases.append(raw_name)
                nodes[cid].provenance.append(prov)
            return nodes[cid]

        def _add_edge(src_id: str, tgt_id: str, rel: RelationType, prov: Provenance, props: Optional[Dict[str, object]] = None) -> None:
            edges.append(
                KGEdge(
                    edge_id=f"e_{uuid.uuid4().hex[:10]}",
                    source_id=src_id,
                    target_id=tgt_id,
                    relation_type=rel,
                    properties=props or {},
                    provenance=prov,
                )
            )

        # Pass 1: Deterministic extraction over DocumentElements
        for elem in elements:
            if elem.element_type in {ElementType.HEADER, ElementType.FOOTER}:
                continue
            prov = Provenance(
                doc_id=elem.doc_id,
                revision=elem.document_revision,
                section=elem.section_number,
                page=elem.page,
                element_id=elem.element_id,
                extraction_method="rule",
                confidence=elem.confidence,
            )

            doc_node = _ensure_node(elem.doc_id, NodeType.DOCUMENT, prov, {"revision": elem.document_revision})
            anchor_node = doc_node

            if elem.section_number:
                sec_name = f"{elem.doc_id}::§{elem.section_number}"
                sec_node = _ensure_node(
                    sec_name,
                    NodeType.SECTION,
                    prov,
                    {"section_number": elem.section_number, "section_title": elem.section_title or "", "doc_id": elem.doc_id},
                )
                _add_edge(doc_node.node_id, sec_node.node_id, RelationType.CONTAINS, prov)
                anchor_node = sec_node

            if elem.element_type == ElementType.TABLE and elem.metadata.get("table_number"):
                tbl_name = f"{elem.doc_id}::Table {elem.metadata['table_number']}"
                tbl_node = _ensure_node(tbl_name, NodeType.TABLE, prov, {"table_number": elem.metadata["table_number"]})
                _add_edge(anchor_node.node_id, tbl_node.node_id, RelationType.CONTAINS, prov)
                anchor_node = tbl_node

            text = elem.text or ""
            found_timers: List[KGNode] = []
            found_states: List[KGNode] = []
            found_msgs: List[KGNode] = []
            found_tests: List[KGNode] = []

            for m in _TIMER_RE.findall(text):
                n = _ensure_node(m, NodeType.TIMER, prov)
                _add_edge(n.node_id, anchor_node.node_id, RelationType.DEFINED_IN, prov)
                found_timers.append(n)

            for m in _COUNTER_RE.findall(text):
                n = _ensure_node(m, NodeType.COUNTER, prov)
                _add_edge(n.node_id, anchor_node.node_id, RelationType.DEFINED_IN, prov)

            for m in _STATE_RE.findall(text):
                n = _ensure_node(m, NodeType.STATE, prov)
                _add_edge(n.node_id, anchor_node.node_id, RelationType.DEFINED_IN, prov)
                found_states.append(n)

            for m in _TEST_ID_RE.findall(text):
                n = _ensure_node(m, NodeType.TEST_CASE, prov)
                _add_edge(n.node_id, anchor_node.node_id, RelationType.DEFINED_IN, prov)
                found_tests.append(n)

            for m in _MSG_RE.findall(text):
                n = _ensure_node(m, NodeType.MESSAGE, prov)
                _add_edge(n.node_id, anchor_node.node_id, RelationType.DEFINED_IN, prov)
                found_msgs.append(n)

            for m in _SIGNAL_RE.findall(text):
                n = _ensure_node(m, NodeType.SIGNAL, prov)
                _add_edge(n.node_id, anchor_node.node_id, RelationType.DEFINED_IN, prov)

            # Link co-occurring TestCases to Timers, States, Messages they verify
            for tc in found_tests:
                for tgt in found_timers + found_states + found_msgs:
                    _add_edge(tc.node_id, tgt.node_id, RelationType.VERIFIES, prov)

            # Link States starting timers in the same element
            low = text.lower()
            if "start" in low or "runs" in low:
                for st in found_states:
                    for tm in found_timers:
                        _add_edge(st.node_id, tm.node_id, RelationType.STARTS_TIMER, prov)

            # Cross-references to sections
            for ref_sec in _SECTION_REF_RE.findall(text):
                if elem.section_number and ref_sec != elem.section_number:
                    ref_node = _ensure_node(
                        f"§{ref_sec}",
                        NodeType.SECTION,
                        prov,
                        {"section_number": ref_sec, "unresolved_doc_ref": True},
                    )
                    _add_edge(anchor_node.node_id, ref_node.node_id, RelationType.REFERENCES, prov)

        # Pass 2: Structured figures (VLM state machines & timing diagrams)
        for fig in figures or []:
            prov = Provenance(
                doc_id=fig.doc_id,
                revision=fig.document_revision,
                section=fig.section_number,
                page=fig.page,
                element_id=f"{fig.figure_id}_el",
                extraction_method="vlm",
                confidence=fig.confidence,
            )
            for tr in fig.transitions:
                s_from = _ensure_node(tr.from_state, NodeType.STATE, prov)
                s_to = _ensure_node(tr.to_state, NodeType.STATE, prov)
                _add_edge(
                    s_from.node_id,
                    s_to.node_id,
                    RelationType.TRANSITIONS_TO,
                    prov,
                    {"trigger": tr.trigger, "condition": tr.condition, "actions": tr.actions},
                )

        return list(nodes.values()), edges
