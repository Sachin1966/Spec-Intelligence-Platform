"""CLI script to build and persist the Knowledge Graph from ingested documents."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from sqlalchemy import select

from app.config import get_settings
from app.database.models import DocumentORM
from app.database.session import SessionLocal, init_db
from app.ingestion.pipeline import read_elements_jsonl
from app.knowledge_graph.extractor import KnowledgeGraphExtractor
from app.knowledge_graph.graph_store import NetworkXGraphStore
from app.schemas.elements import StructuredFigure


def _read_figures_jsonl(path: Path) -> list[StructuredFigure]:
    if not path.exists():
        return []
    out: list[StructuredFigure] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(StructuredFigure.model_validate_json(line))
    return out


def main() -> None:
    settings = get_settings()
    init_db()
    extractor = KnowledgeGraphExtractor()
    store = NetworkXGraphStore()

    with SessionLocal() as db:
        docs = db.scalars(select(DocumentORM)).all()
        for doc in docs:
            elem_path = settings.processed_dir / doc.doc_id / "elements.jsonl"
            fig_path = settings.processed_dir / doc.doc_id / "figures.jsonl"
            if not elem_path.exists():
                continue
            elems = read_elements_jsonl(elem_path)
            figs = _read_figures_jsonl(fig_path)
            nodes, edges = extractor.extract_from_elements(elems, figs)
            for n in nodes:
                store.add_node(n)
            for e in edges:
                store.add_edge(e)

    stale = store.flag_stale_references()
    store.save(settings.graph_dir)
    stats = store.stats()
    stats["merges"] = len(extractor.resolver.merge_log)
    stats["stale_references_flagged"] = stale
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
