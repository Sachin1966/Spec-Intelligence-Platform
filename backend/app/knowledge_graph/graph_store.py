from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx

from app.knowledge_graph.ontology import validate_edge
from app.schemas.kg import KGEdge, KGNode, NodeType, RelationType
from app.utils.logging import get_logger

logger = get_logger("knowledge_graph.store")


class NetworkXGraphStore:
    """
    Local-first Knowledge Graph store backed by NetworkX MultiDiGraph
    with ontology validation, provenance retention, and JSON/GraphML export.
    """

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()
        self.nodes: Dict[str, KGNode] = {}
        self.edges: Dict[str, KGEdge] = {}
        self.rejected_edges: List[Dict[str, Any]] = []

    def add_node(self, node: KGNode) -> None:
        if node.node_id in self.nodes:
            existing = self.nodes[node.node_id]
            for alias in node.aliases:
                if alias not in existing.aliases:
                    existing.aliases.append(alias)
            existing.provenance.extend(node.provenance)
            existing.properties.update(node.properties)
        else:
            self.nodes[node.node_id] = node
        self.graph.add_node(
            node.node_id,
            canonical_name=node.canonical_name,
            node_type=node.node_type.value,
        )

    def add_edge(self, edge: KGEdge) -> bool:
        src = self.nodes.get(edge.source_id)
        tgt = self.nodes.get(edge.target_id)
        if src is None or tgt is None:
            self.rejected_edges.append(
                {"edge_id": edge.edge_id, "reason": "missing_endpoint", "source": edge.source_id, "target": edge.target_id}
            )
            return False

        if not validate_edge(src.node_type, edge.relation_type, tgt.node_type):
            self.rejected_edges.append(
                {
                    "edge_id": edge.edge_id,
                    "reason": "ontology_violation",
                    "triple": f"({src.node_type.value})-[{edge.relation_type.value}]->({tgt.node_type.value})",
                }
            )
            logger.warning(
                "Rejected invalid edge %s: (%s)-[%s]->(%s)",
                edge.edge_id,
                src.node_type.value,
                edge.relation_type.value,
                tgt.node_type.value,
            )
            return False

        self.edges[edge.edge_id] = edge
        self.graph.add_edge(
            edge.source_id,
            edge.target_id,
            key=edge.edge_id,
            relation_type=edge.relation_type.value,
        )
        return True

    def find_entities(
        self,
        query: Optional[str] = None,
        node_type: Optional[NodeType] = None,
        limit: int = 50,
    ) -> List[KGNode]:
        q_low = query.lower().strip() if query else None
        matched: List[KGNode] = []
        for node in self.nodes.values():
            if node_type is not None and node.node_type != node_type:
                continue
            if q_low:
                haystack = [node.canonical_name.lower(), node.node_id.lower()] + [a.lower() for a in node.aliases]
                if not any(q_low in h for h in haystack):
                    continue
            matched.append(node)
            if len(matched) >= limit:
                break
        return matched

    def get_neighbors(
        self,
        node_id: str,
        relation_type: Optional[RelationType] = None,
        max_hops: int = 1,
    ) -> Dict[str, Any]:
        if node_id not in self.graph:
            return {"nodes": [], "edges": []}

        visited_nodes = {node_id}
        frontier = {node_id}
        collected_edges: List[KGEdge] = []

        for _ in range(max_hops):
            next_frontier = set()
            for u in frontier:
                for _, v, key, _ in self.graph.out_edges(u, keys=True, data=True):
                    edge = self.edges.get(key)
                    if edge and (relation_type is None or edge.relation_type == relation_type):
                        collected_edges.append(edge)
                        if v not in visited_nodes:
                            visited_nodes.add(v)
                            next_frontier.add(v)
                for src, _, key, _ in self.graph.in_edges(u, keys=True, data=True):
                    edge = self.edges.get(key)
                    if edge and (relation_type is None or edge.relation_type == relation_type):
                        collected_edges.append(edge)
                        if src not in visited_nodes:
                            visited_nodes.add(src)
                            next_frontier.add(src)
            frontier = next_frontier
            if not frontier:
                break

        return {
            "nodes": [self.nodes[nid] for nid in visited_nodes if nid in self.nodes],
            "edges": collected_edges,
        }

    def find_paths(self, source_id: str, target_id: str, max_hops: int = 3) -> List[List[str]]:
        if source_id not in self.graph or target_id not in self.graph:
            return []
        undirected = self.graph.to_undirected()
        try:
            paths = list(nx.all_simple_paths(undirected, source=source_id, target=target_id, cutoff=max_hops))
            return paths[:10]
        except nx.NetworkXNoPath:
            return []

    def flag_stale_references(self) -> int:
        """Flag REFERENCES edges pointing to unresolved section numbers that do not exist in base specs."""
        known_sections = {
            str(n.properties.get("section_number"))
            for n in self.nodes.values()
            if n.node_type == NodeType.SECTION and not n.properties.get("unresolved_doc_ref")
        }
        flagged = 0
        for edge in self.edges.values():
            if edge.relation_type == RelationType.REFERENCES:
                tgt = self.nodes.get(edge.target_id)
                if tgt and tgt.properties.get("unresolved_doc_ref"):
                    sec_num = str(tgt.properties.get("section_number", ""))
                    if sec_num and sec_num not in known_sections:
                        edge.properties["stale_reference"] = True
                        flagged += 1
        return flagged

    def stats(self) -> Dict[str, Any]:
        node_counts = Counter(n.node_type.value for n in self.nodes.values())
        edge_counts = Counter(e.relation_type.value for e in self.edges.values())
        orphans = [nid for nid in self.graph.nodes if self.graph.degree(nid) == 0]
        return {
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "rejected_edges": len(self.rejected_edges),
            "orphan_nodes": len(orphans),
            "node_counts_by_type": dict(node_counts),
            "edge_counts_by_type": dict(edge_counts),
        }

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "nodes": [n.model_dump() for n in self.nodes.values()],
            "edges": [e.model_dump() for e in self.edges.values()],
            "rejected_edges": self.rejected_edges,
        }
        (directory / "knowledge_graph.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        nx.write_graphml(self.graph, str(directory / "knowledge_graph.graphml"))

    def load(self, directory: Path) -> bool:
        path = directory / "knowledge_graph.json"
        if not path.exists():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        self.graph.clear()
        self.nodes.clear()
        self.edges.clear()
        self.rejected_edges = data.get("rejected_edges", [])
        for n_raw in data.get("nodes", []):
            self.add_node(KGNode.model_validate(n_raw))
        for e_raw in data.get("edges", []):
            edge = KGEdge.model_validate(e_raw)
            self.edges[edge.edge_id] = edge
            self.graph.add_edge(edge.source_id, edge.target_id, key=edge.edge_id, relation_type=edge.relation_type.value)
        return True
