"""CLI entrypoint: specqa ask "<question>" [--trace] [--docs doc1,doc2]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.agent.react_agent import SpecIntelligenceAgent
from app.agent.tools import AgentToolset
from app.config import get_settings
from app.database.session import SessionLocal, init_db
from app.knowledge_graph.graph_store import NetworkXGraphStore
from app.multimodal.visual_retrieval import VisualPageIndex
from app.retrieval.hybrid import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(prog="specqa", description="Query Spec Intelligence Agentic RAG.")
    sub = parser.add_subparsers(dest="command", required=True)
    ask_p = sub.add_parser("ask", help="Ask an engineering specification question.")
    ask_p.add_argument("question", type=str)
    ask_p.add_argument("--trace", action="store_true", help="Print full agent execution trace")
    ask_p.add_argument("--docs", default="", help="Comma-separated doc_id filter")
    args = parser.parse_args()

    settings = get_settings()
    init_db()
    retriever = HybridRetriever(use_hashing_fallback=(settings.embedding_model == "hashing"))
    retriever.load(settings.indexes_dir)
    kg = NetworkXGraphStore()
    kg.load(settings.graph_dir)
    vindex = VisualPageIndex()
    vindex.load(settings.indexes_dir)

    doc_ids = [d.strip() for d in args.docs.split(",") if d.strip()] if args.docs else None

    with SessionLocal() as db:
        toolset = AgentToolset(retriever=retriever, graph_store=kg, visual_index=vindex, settings=settings)
        agent = SpecIntelligenceAgent(toolset=toolset, db=db, settings=settings)
        resp = agent.answer(args.question, doc_ids=doc_ids, include_trace=args.trace)

    print(f"\nAnswer ({resp.category.value}, declined={resp.declined}):\n{resp.answer}\n")
    if resp.citations:
        print("Citations:")
        for c in resp.citations:
            print(f"  - {c.format_tag()} (verified={c.verified})")
    if args.trace and resp.trace:
        print("\nTrace:")
        print(json.dumps(resp.trace.model_dump(), indent=2))


if __name__ == "__main__":
    main()
