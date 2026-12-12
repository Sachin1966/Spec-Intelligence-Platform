from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import Settings, get_settings
from app.ingestion.pipeline import read_elements_jsonl
from app.knowledge_graph.graph_query import execute_graph_query
from app.knowledge_graph.graph_store import NetworkXGraphStore
from app.multimodal.visual_retrieval import VisualPageIndex
from app.retrieval.hybrid import HybridRetriever
from app.schemas.agent import ToolCallRecord
from app.schemas.elements import StitchedTable, StructuredFigure
from app.schemas.kg import GraphQueryRequest, NodeType, RelationType
from app.schemas.retrieval import SearchFilters
from app.utils.logging import get_logger

logger = get_logger("agent.tools")


class AgentToolset:
    """Typed, logged tool suite exposed to the ReAct agent."""

    def __init__(
        self,
        retriever: HybridRetriever,
        graph_store: NetworkXGraphStore,
        visual_index: Optional[VisualPageIndex] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.retriever = retriever
        self.graph_store = graph_store
        self.visual_index = visual_index or VisualPageIndex()
        self.settings = settings or get_settings()

    def search_text(
        self,
        query: str,
        k: int = 8,
        doc_ids: Optional[List[str]] = None,
        revisions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        filters = SearchFilters(doc_ids=doc_ids, revisions=revisions) if (doc_ids or revisions) else None
        hits = self.retriever.search_hybrid(query, k=k, filters=filters)
        return {
            "hits": [
                {
                    "chunk_id": h.chunk_id,
                    "doc_id": h.doc_id,
                    "revision": h.document_revision,
                    "section": h.section,
                    "page": h.page,
                    "element_type": h.element_type.value,
                    "element_id": h.element_ids[0] if h.element_ids else None,
                    "region": h.bbox.to_compact_str() if h.bbox else h.element_type.value,
                    "score": h.score,
                    "text": h.text,
                }
                for h in hits
            ]
        }

    def search_pages(self, query: str, k: int = 5) -> Dict[str, Any]:
        hits = self.visual_index.search(query, k=k, settings=self.settings)
        return {
            "pages": [
                {
                    "doc_id": h.doc_id,
                    "revision": h.document_revision,
                    "page": h.page,
                    "score": h.score,
                    "image_path": h.image_path,
                    "mapped_element_ids": h.mapped_element_ids,
                }
                for h in hits
            ]
        }

    def graph_query(
        self,
        entity_name: Optional[str] = None,
        node_type: Optional[str] = None,
        relation_type: Optional[str] = None,
        target_entity: Optional[str] = None,
        max_hops: int = 2,
    ) -> Dict[str, Any]:
        req = GraphQueryRequest(
            entity_name=entity_name,
            node_type=NodeType(node_type) if node_type else None,
            relation_type=RelationType(relation_type) if relation_type else None,
            target_entity=target_entity,
            max_hops=max_hops,
        )
        res = execute_graph_query(self.graph_store, req)
        return {
            "nodes": [
                {
                    "node_id": n.node_id,
                    "canonical_name": n.canonical_name,
                    "node_type": n.node_type.value,
                    "provenance": [p.model_dump() for p in n.provenance[:2]],
                }
                for n in res.nodes[:15]
            ],
            "edges": [
                {
                    "source_id": e.source_id,
                    "relation_type": e.relation_type.value,
                    "target_id": e.target_id,
                    "provenance": e.provenance.model_dump(),
                }
                for e in res.edges[:20]
            ],
            "paths": res.paths,
        }

    def get_section(self, doc_id: str, section_number: str) -> Dict[str, Any]:
        elem_path = self.settings.processed_dir / doc_id / "elements.jsonl"
        elems = read_elements_jsonl(elem_path)
        matched = [
            e for e in elems if e.section_number and e.section_number.startswith(section_number)
        ]
        return {
            "doc_id": doc_id,
            "section_number": section_number,
            "elements": [
                {
                    "element_id": e.element_id,
                    "doc_id": e.doc_id,
                    "revision": e.document_revision,
                    "section": e.section_number,
                    "page": e.page,
                    "element_type": e.element_type.value,
                    "region": e.bbox.to_compact_str() if e.bbox else e.element_type.value,
                    "text": e.text,
                }
                for e in matched
            ],
        }

    def get_table(self, table_id: str, doc_id: Optional[str] = None) -> Dict[str, Any]:
        search_dirs = (
            [self.settings.processed_dir / doc_id]
            if doc_id
            else [p for p in self.settings.processed_dir.iterdir() if p.is_dir()]
        )
        for d in search_dirs:
            t_path = d / "tables.jsonl"
            if not t_path.exists():
                continue
            for line in t_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                tbl = StitchedTable.model_validate_json(line)
                if tbl.table_id == table_id or (tbl.table_number and tbl.table_number == table_id):
                    return tbl.model_dump()
        return {"error": f"Table '{table_id}' not found"}

    def get_figure(self, figure_id: str, doc_id: Optional[str] = None) -> Dict[str, Any]:
        search_dirs = (
            [self.settings.processed_dir / doc_id]
            if doc_id
            else [p for p in self.settings.processed_dir.iterdir() if p.is_dir()]
        )
        for d in search_dirs:
            f_path = d / "figures.jsonl"
            if not f_path.exists():
                continue
            for line in f_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                fig = StructuredFigure.model_validate_json(line)
                if fig.figure_id == figure_id or (fig.figure_number and fig.figure_number == figure_id):
                    return fig.model_dump()
        return {"error": f"Figure '{figure_id}' not found"}

    def resolve_entity(self, name: str) -> Dict[str, Any]:
        nodes = self.graph_store.find_entities(query=name, limit=5)
        return {
            "query": name,
            "matches": [
                {
                    "node_id": n.node_id,
                    "canonical_name": n.canonical_name,
                    "node_type": n.node_type.value,
                    "aliases": n.aliases,
                }
                for n in nodes
            ],
        }

    def execute(self, step: int, tool_name: str, arguments: Dict[str, Any]) -> tuple[Dict[str, Any], ToolCallRecord]:
        t0 = time.perf_counter()
        fn_map = {
            "search_text": self.search_text,
            "search_pages": self.search_pages,
            "graph_query": self.graph_query,
            "get_section": self.get_section,
            "get_table": self.get_table,
            "get_figure": self.get_figure,
            "resolve_entity": self.resolve_entity,
        }
        if tool_name not in fn_map:
            rec = ToolCallRecord(step=step, tool_name=tool_name, arguments=arguments, error=f"Unknown tool: {tool_name}")
            return {"error": rec.error}, rec

        try:
            out = fn_map[tool_name](**arguments)
            dur = round((time.perf_counter() - t0) * 1000.0, 2)
            hits = out.get("hits") or out.get("pages") or out.get("nodes") or out.get("elements") or out.get("matches") or []
            top_score = hits[0].get("score") if hits and isinstance(hits[0], dict) and "score" in hits[0] else None
            rec = ToolCallRecord(
                step=step,
                tool_name=tool_name,
                arguments=arguments,
                hit_count=len(hits) if isinstance(hits, list) else (1 if "error" not in out else 0),
                top_score=top_score,
                duration_ms=dur,
                error=out.get("error"),
                summary=f"{tool_name} returned {len(hits) if isinstance(hits, list) else 1} items",
            )
            return out, rec
        except Exception as exc:
            dur = round((time.perf_counter() - t0) * 1000.0, 2)
            rec = ToolCallRecord(step=step, tool_name=tool_name, arguments=arguments, duration_ms=dur, error=str(exc))
            return {"error": str(exc)}, rec
