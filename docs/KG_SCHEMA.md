# Knowledge Graph Schema (`KG_SCHEMA.md`)

## Node Types (18)
`Document`, `Section`, `Table`, `Figure`, `Message`, `DataObject`, `Field`, `State`, `Timer`, `Counter`, `Signal`, `Role`, `TestCase`, `Requirement`, `VIFField`, `PowerProfile`, `Router`, `Adapter`.

## Relationship Types (14)
`DEFINED_IN`, `REFERENCES`, `SENT_BY`, `RESPONDS_TO`, `CONTAINS`, `TRANSITIONS_TO`, `STARTS_TIMER`, `STOPS_TIMER`, `HAS_FIELD`, `TESTS`, `VERIFIES`, `APPLIES_WHEN`, `TUNNELS`, `SUPERSEDES`.

## Validation & Entity Resolution Policy
- **Ontology Enforcement (`ontology.py`):** Every edge is checked against `ALLOWED_SCHEMA_RULES` before insertion; invalid triples (e.g., `State -[TRANSITIONS_TO]-> Timer`) are rejected and recorded in `rejected_edges`.
- **Entity Resolution (`entity_resolution.py`):** Normalizes formatting variants (e.g., `"Source Capabilities message"` → `Source_Capabilities`) via exact normalized/alias lookup and records every merge in `MergeLogEntry`. Distinct identifiers are never merged based on fuzzy similarity alone.
- **Stale Cross-Reference Detection:** `flag_stale_references()` inspects `REFERENCES` edges pointing to unresolved section numbers and marks `stale_reference=True` if missing from base specifications.
