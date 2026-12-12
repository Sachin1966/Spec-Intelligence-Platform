from __future__ import annotations

from typing import Dict, Set, Tuple

from app.schemas.kg import NodeType, RelationType

# Allowed (source_type, relation_type, target_type) triples
ALLOWED_SCHEMA_RULES: Dict[RelationType, Set[Tuple[NodeType, NodeType]]] = {
    RelationType.DEFINED_IN: {
        (src, dst)
        for src in NodeType
        for dst in (NodeType.DOCUMENT, NodeType.SECTION, NodeType.TABLE, NodeType.FIGURE)
    },
    RelationType.REFERENCES: {
        (src, dst)
        for src in (NodeType.DOCUMENT, NodeType.SECTION, NodeType.TEST_CASE, NodeType.REQUIREMENT)
        for dst in (NodeType.DOCUMENT, NodeType.SECTION, NodeType.TABLE, NodeType.FIGURE)
    },
    RelationType.SENT_BY: {
        (NodeType.MESSAGE, NodeType.ROLE),
    },
    RelationType.RESPONDS_TO: {
        (NodeType.MESSAGE, NodeType.MESSAGE),
        (NodeType.STATE, NodeType.MESSAGE),
    },
    RelationType.CONTAINS: {
        (NodeType.DOCUMENT, NodeType.SECTION),
        (NodeType.SECTION, NodeType.SECTION),
        (NodeType.SECTION, NodeType.TABLE),
        (NodeType.SECTION, NodeType.FIGURE),
        (NodeType.MESSAGE, NodeType.DATA_OBJECT),
        (NodeType.DATA_OBJECT, NodeType.FIELD),
    },
    RelationType.TRANSITIONS_TO: {
        (NodeType.STATE, NodeType.STATE),
    },
    RelationType.STARTS_TIMER: {
        (NodeType.STATE, NodeType.TIMER),
        (NodeType.MESSAGE, NodeType.TIMER),
    },
    RelationType.STOPS_TIMER: {
        (NodeType.STATE, NodeType.TIMER),
        (NodeType.MESSAGE, NodeType.TIMER),
    },
    RelationType.HAS_FIELD: {
        (NodeType.DATA_OBJECT, NodeType.FIELD),
        (NodeType.MESSAGE, NodeType.FIELD),
        (NodeType.MESSAGE, NodeType.DATA_OBJECT),
    },
    RelationType.TESTS: {
        (NodeType.TEST_CASE, tgt)
        for tgt in (
            NodeType.REQUIREMENT,
            NodeType.MESSAGE,
            NodeType.STATE,
            NodeType.TIMER,
            NodeType.COUNTER,
            NodeType.SIGNAL,
            NodeType.POWER_PROFILE,
        )
    },
    RelationType.VERIFIES: {
        (NodeType.TEST_CASE, tgt)
        for tgt in (
            NodeType.REQUIREMENT,
            NodeType.MESSAGE,
            NodeType.STATE,
            NodeType.TIMER,
            NodeType.COUNTER,
            NodeType.SIGNAL,
        )
    },
    RelationType.APPLIES_WHEN: {
        (NodeType.TEST_CASE, NodeType.VIF_FIELD),
        (NodeType.REQUIREMENT, NodeType.VIF_FIELD),
    },
    RelationType.TUNNELS: {
        (NodeType.ADAPTER, NodeType.ROUTER),
        (NodeType.ROUTER, NodeType.ADAPTER),
        (NodeType.ADAPTER, NodeType.MESSAGE),
    },
    RelationType.SUPERSEDES: {
        (NodeType.DOCUMENT, NodeType.DOCUMENT),
        (NodeType.SECTION, NodeType.SECTION),
    },
}


def validate_edge(source_type: NodeType, relation_type: RelationType, target_type: NodeType) -> bool:
    """Validate whether (source_type, relation_type, target_type) conforms to the KG ontology."""
    allowed_pairs = ALLOWED_SCHEMA_RULES.get(relation_type)
    if not allowed_pairs:
        return False
    return (source_type, target_type) in allowed_pairs
