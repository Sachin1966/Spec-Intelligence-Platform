from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query

from app.config import get_settings
from app.knowledge_graph.graph_query import execute_graph_query
from app.knowledge_graph.graph_store import NetworkXGraphStore
from app.schemas.kg import GraphQueryRequest, GraphQueryResult, KGEdge, KGNode, NodeType, RelationType

router = APIRouter(prefix="/api/graph", tags=["knowledge_graph"])


@lru_cache(maxsize=1)
def _load_store() -> NetworkXGraphStore:
    settings = get_settings()
    store = NetworkXGraphStore()
    store.load(settings.graph_dir)
    return store


@router.get("/entities", response_model=List[KGNode])
def list_entities(
    q: Optional[str] = Query(None),
    node_type: Optional[NodeType] = Query(None),
    limit: int = Query(50, ge=1, le=500),
) -> List[KGNode]:
    store = _load_store()
    return store.find_entities(query=q, node_type=node_type, limit=limit)


@router.get("/relationships", response_model=List[KGEdge])
def list_relationships(
    relation_type: Optional[RelationType] = Query(None),
    limit: int = Query(100, ge=1, le=500),
) -> List[KGEdge]:
    store = _load_store()
    edges = list(store.edges.values())
    if relation_type is not None:
        edges = [e for e in edges if e.relation_type == relation_type]
    return edges[:limit]


@router.get("/query", response_model=GraphQueryResult)
def query_graph(
    entity_name: Optional[str] = Query(None),
    node_id: Optional[str] = Query(None),
    node_type: Optional[NodeType] = Query(None),
    relation_type: Optional[RelationType] = Query(None),
    target_entity: Optional[str] = Query(None),
    max_hops: int = Query(2, ge=1, le=5),
    limit: int = Query(50, ge=1, le=500),
) -> GraphQueryResult:
    store = _load_store()
    req = GraphQueryRequest(
        entity_name=entity_name,
        node_id=node_id,
        node_type=node_type,
        relation_type=relation_type,
        target_entity=target_entity,
        max_hops=max_hops,
        limit=limit,
    )
    return execute_graph_query(store, req)


@router.get("/stats")
def graph_stats() -> Dict[str, Any]:
    store = _load_store()
    return store.stats()
