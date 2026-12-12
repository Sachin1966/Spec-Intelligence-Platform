from __future__ import annotations

from typing import List

from app.knowledge_graph.graph_store import NetworkXGraphStore
from app.schemas.kg import GraphQueryRequest, GraphQueryResult, KGEdge, KGNode


def execute_graph_query(store: NetworkXGraphStore, req: GraphQueryRequest) -> GraphQueryResult:
    matched_nodes: List[KGNode] = []
    matched_edges: List[KGEdge] = []
    paths: List[List[str]] = []

    if req.node_id and req.node_id in store.nodes:
        matched_nodes = [store.nodes[req.node_id]]
    else:
        matched_nodes = store.find_entities(query=req.entity_name, node_type=req.node_type, limit=req.limit)

    if req.target_entity and matched_nodes:
        targets = store.find_entities(query=req.target_entity, limit=5)
        if targets:
            paths = store.find_paths(matched_nodes[0].node_id, targets[0].node_id, max_hops=req.max_hops)

    seen_node_ids = {n.node_id for n in matched_nodes}
    seen_edge_ids = set()
    for node in list(matched_nodes)[:10]:
        nb = store.get_neighbors(node.node_id, relation_type=req.relation_type, max_hops=req.max_hops)
        for n in nb["nodes"]:
            if n.node_id not in seen_node_ids:
                seen_node_ids.add(n.node_id)
                matched_nodes.append(n)
        for e in nb["edges"]:
            if e.edge_id not in seen_edge_ids:
                seen_edge_ids.add(e.edge_id)
                matched_edges.append(e)

    return GraphQueryResult(
        nodes=matched_nodes[: req.limit],
        edges=matched_edges[: req.limit],
        paths=paths,
        total_nodes_matched=len(matched_nodes),
        total_edges_matched=len(matched_edges),
    )
