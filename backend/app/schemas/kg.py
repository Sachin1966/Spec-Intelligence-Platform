from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class NodeType(str, Enum):
    DOCUMENT = "Document"
    SECTION = "Section"
    TABLE = "Table"
    FIGURE = "Figure"
    MESSAGE = "Message"
    DATA_OBJECT = "DataObject"
    FIELD = "Field"
    STATE = "State"
    TIMER = "Timer"
    COUNTER = "Counter"
    SIGNAL = "Signal"
    ROLE = "Role"
    TEST_CASE = "TestCase"
    REQUIREMENT = "Requirement"
    VIF_FIELD = "VIFField"
    POWER_PROFILE = "PowerProfile"
    ROUTER = "Router"
    ADAPTER = "Adapter"


class RelationType(str, Enum):
    DEFINED_IN = "DEFINED_IN"
    REFERENCES = "REFERENCES"
    SENT_BY = "SENT_BY"
    RESPONDS_TO = "RESPONDS_TO"
    CONTAINS = "CONTAINS"
    TRANSITIONS_TO = "TRANSITIONS_TO"
    STARTS_TIMER = "STARTS_TIMER"
    STOPS_TIMER = "STOPS_TIMER"
    HAS_FIELD = "HAS_FIELD"
    TESTS = "TESTS"
    VERIFIES = "VERIFIES"
    APPLIES_WHEN = "APPLIES_WHEN"
    TUNNELS = "TUNNELS"
    SUPERSEDES = "SUPERSEDES"


class Provenance(BaseModel):
    doc_id: str
    revision: str
    section: Optional[str] = None
    page: int
    element_id: str
    extraction_method: str  # rule | llm | vlm
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class KGNode(BaseModel):
    node_id: str
    canonical_name: str
    node_type: NodeType
    aliases: List[str] = Field(default_factory=list)
    properties: Dict[str, Any] = Field(default_factory=dict)
    provenance: List[Provenance] = Field(default_factory=list)


class KGEdge(BaseModel):
    edge_id: str
    source_id: str
    target_id: str
    relation_type: RelationType
    properties: Dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance


class MergeLogEntry(BaseModel):
    canonical_id: str
    canonical_name: str
    merged_alias: str
    node_type: NodeType
    match_reason: str
    confidence: float = Field(ge=0.0, le=1.0)


class GraphQueryRequest(BaseModel):
    entity_name: Optional[str] = None
    node_id: Optional[str] = None
    node_type: Optional[NodeType] = None
    relation_type: Optional[RelationType] = None
    target_entity: Optional[str] = None
    max_hops: int = Field(default=2, ge=1, le=5)
    limit: int = Field(default=50, ge=1, le=500)


class GraphQueryResult(BaseModel):
    nodes: List[KGNode] = Field(default_factory=list)
    edges: List[KGEdge] = Field(default_factory=list)
    paths: List[List[str]] = Field(default_factory=list)
    total_nodes_matched: int = 0
    total_edges_matched: int = 0
