from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from app.schemas.kg import MergeLogEntry, NodeType


def normalize_entity_name(raw_name: str, node_type: NodeType) -> str:
    """
    Normalize known formatting variants without merging distinct entities:
    e.g. 'Source Capabilities message' -> 'Source_Capabilities'
    """
    cleaned = raw_name.strip().strip('"\'`')
    if node_type == NodeType.MESSAGE:
        cleaned = re.sub(r"\s+message$", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"\s+", "_", cleaned)
    elif node_type in {NodeType.TEST_CASE, NodeType.TIMER, NodeType.COUNTER, NodeType.STATE}:
        cleaned = re.sub(r"\s+", "", cleaned)
    return cleaned


class EntityResolver:
    """Maintains canonical entity IDs, exact alias mappings, and an auditable merge log."""

    def __init__(self) -> None:
        self._alias_to_canonical: Dict[Tuple[NodeType, str], str] = {}
        self._canonical_names: Dict[str, str] = {}
        self.merge_log: List[MergeLogEntry] = []

    def resolve_or_register(
        self,
        raw_name: str,
        node_type: NodeType,
        confidence: float = 1.0,
    ) -> Tuple[str, str]:
        """Return (canonical_node_id, canonical_name) for an extracted entity mention."""
        norm = normalize_entity_name(raw_name, node_type)
        key = (node_type, norm.lower())

        if key in self._alias_to_canonical:
            cid = self._alias_to_canonical[key]
            cname = self._canonical_names[cid]
            if raw_name.strip() != cname:
                self.merge_log.append(
                    MergeLogEntry(
                        canonical_id=cid,
                        canonical_name=cname,
                        merged_alias=raw_name.strip(),
                        node_type=node_type,
                        match_reason="normalized_exact_match",
                        confidence=confidence,
                    )
                )
            return cid, cname

        cid = f"{node_type.value}:{norm}"
        self._alias_to_canonical[key] = cid
        self._canonical_names[cid] = norm
        if raw_name.strip() != norm:
            self._alias_to_canonical[(node_type, raw_name.strip().lower())] = cid
            self.merge_log.append(
                MergeLogEntry(
                    canonical_id=cid,
                    canonical_name=norm,
                    merged_alias=raw_name.strip(),
                    node_type=node_type,
                    match_reason="normalization_canonicalization",
                    confidence=confidence,
                )
            )
        return cid, norm

    def lookup(self, query_name: str, node_type: Optional[NodeType] = None) -> Optional[str]:
        q_low = query_name.strip().lower()
        if node_type is not None:
            norm = normalize_entity_name(query_name, node_type).lower()
            return self._alias_to_canonical.get((node_type, norm)) or self._alias_to_canonical.get((node_type, q_low))

        for (nt, alias), cid in self._alias_to_canonical.items():
            norm = normalize_entity_name(query_name, nt).lower()
            if alias == q_low or alias == norm:
                return cid
        return None
