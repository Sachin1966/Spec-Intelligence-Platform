from __future__ import annotations

import time
import tracemalloc
import uuid
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from app.agent.react_agent import SpecIntelligenceAgent
from app.agent.tools import AgentToolset
from app.config import Settings, get_settings
from app.database.models import EvaluationRunORM
from app.evaluation.metrics import (
    citation_accuracy_score,
    faithfulness_score,
    percentile_latency,
    recall_at_k,
    reciprocal_rank,
    token_f1_correctness,
)
from app.knowledge_graph.graph_store import NetworkXGraphStore
from app.multimodal.visual_retrieval import VisualPageIndex
from app.retrieval.hybrid import HybridRetriever
from app.schemas.evaluation import AblationConfig, AblationRunResult, EvalMetrics, GoldQuestion


def run_ablation(
    config: AblationConfig,
    questions: List[GoldQuestion],
    dataset_name: str,
    db: Session,
    retriever: Optional[HybridRetriever] = None,
    graph_store: Optional[NetworkXGraphStore] = None,
    visual_index: Optional[VisualPageIndex] = None,
    settings: Optional[Settings] = None,
) -> AblationRunResult:
    """
    Execute Ablation Configuration A-F over a GoldQuestion list and persist results.
    - A: Naive dense RAG
    - B: Dense + BM25 + RRF + Reranking
    - C: Vision retrieval only
    - D: Hybrid (B) + Vision (C)
    - E: D + Knowledge Graph
    - F: E + Full Agent (Planning, Reflection, Claim & Citation Verification)
    """
    settings = settings or get_settings()
    if retriever is None:
        retriever = HybridRetriever(use_hashing_fallback=(settings.embedding_model == "hashing"))
        retriever.load(settings.indexes_dir)
    if graph_store is None:
        graph_store = NetworkXGraphStore()
        graph_store.load(settings.graph_dir)
    if visual_index is None:
        visual_index = VisualPageIndex()
        visual_index.load(settings.indexes_dir)

    toolset = AgentToolset(retriever=retriever, graph_store=graph_store, visual_index=visual_index, settings=settings)
    agent = SpecIntelligenceAgent(toolset=toolset, db=db, settings=settings)

    tracemalloc.start()
    recalls: List[float] = []
    mrrs: List[float] = []
    correctness_scores: List[float] = []
    faith_scores: List[float] = []
    cit_scores: List[float] = []
    refusal_hits: List[float] = []
    latencies: List[float] = []
    tokens_list: List[int] = []
    per_cat: Dict[str, List[float]] = defaultdict(list)

    for gq in questions:
        t0 = time.perf_counter()
        retrieved_refs: List[Tuple[str, int]] = []
        answer_text = ""
        declined = False
        tokens = 0

        if config == AblationConfig.A:
            hits = retriever.search_dense(gq.question, k=10)
            retrieved_refs = [(h.doc_id, h.page) for h in hits]
            answer_text = " ".join(h.text for h in hits[:3])
        elif config == AblationConfig.B:
            hits = retriever.search_hybrid(gq.question, k=10, use_reranker=True)
            retrieved_refs = [(h.doc_id, h.page) for h in hits]
            answer_text = " ".join(h.text for h in hits[:3])
        elif config == AblationConfig.C:
            vhits = visual_index.search(gq.question, k=10, settings=settings)
            retrieved_refs = [(v.doc_id, v.page) for v in vhits]
            answer_text = " ".join(v.visual_summary or "" for v in vhits[:3])
        elif config == AblationConfig.D:
            hits = retriever.search_hybrid(gq.question, k=8, use_reranker=True)
            vhits = visual_index.search(gq.question, k=4, settings=settings)
            retrieved_refs = [(h.doc_id, h.page) for h in hits] + [(v.doc_id, v.page) for v in vhits]
            answer_text = " ".join(h.text for h in hits[:3])
        elif config == AblationConfig.E:
            hits = retriever.search_hybrid(gq.question, k=8, use_reranker=True)
            kg_res = toolset.graph_query(entity_name=gq.question.split()[0], max_hops=2)
            retrieved_refs = [(h.doc_id, h.page) for h in hits]
            for n in kg_res.get("nodes", []):
                for p in n.get("provenance", []):
                    retrieved_refs.append((p["doc_id"], p["page"]))
            answer_text = " ".join(h.text for h in hits[:3])
        else:
            resp = agent.answer(gq.question, ablation_config="F", include_trace=True)
            declined = resp.declined
            answer_text = resp.answer
            for ev in resp.evidence_snippets:
                if ev.get("doc_id") and ev.get("page"):
                    retrieved_refs.append((str(ev["doc_id"]), int(ev["page"])))
            for cit in resp.citations:
                retrieved_refs.append((cit.doc_id, cit.page))
            if resp.trace:
                tokens = resp.trace.tokens_used
                if resp.trace.claim_verifications:
                    faith_scores.append(faithfulness_score(resp.trace.claim_verifications))
                if resp.citations:
                    cit_scores.append(citation_accuracy_score(resp.citations))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)
        tokens_list.append(tokens)

        if gq.expected_refusal:
            refusal_ok = 1.0 if declined else 0.0
            refusal_hits.append(refusal_ok)
            per_cat[gq.category].append(refusal_ok)
        else:
            r10 = recall_at_k(retrieved_refs, gq.gold_evidence, k=10)
            mrr = reciprocal_rank(retrieved_refs, gq.gold_evidence)
            corr = 0.0 if declined else token_f1_correctness(answer_text, gq.expected_answer)
            recalls.append(r10)
            mrrs.append(mrr)
            correctness_scores.append(corr)
            refusal_hits.append(0.0 if declined else 1.0)
            per_cat[gq.category].append(corr)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics = EvalMetrics(
        recall_at_10=round(sum(recalls) / max(len(recalls), 1), 4),
        mrr=round(sum(mrrs) / max(len(mrrs), 1), 4),
        answer_correctness=round(sum(correctness_scores) / max(len(correctness_scores), 1), 4),
        faithfulness=round(sum(faith_scores) / max(len(faith_scores), 1), 4) if faith_scores else 0.0,
        citation_accuracy=round(sum(cit_scores) / max(len(cit_scores), 1), 4) if cit_scores else 0.0,
        refusal_accuracy=round(sum(refusal_hits) / max(len(refusal_hits), 1), 4),
        p50_latency_ms=percentile_latency(latencies, 50),
        p95_latency_ms=percentile_latency(latencies, 95),
        avg_tokens_per_query=round(sum(tokens_list) / max(len(tokens_list), 1), 2),
        peak_memory_mb=round(peak_bytes / (1024 * 1024), 3),
    )

    per_category_summary = {
        cat: {"avg_score": round(sum(vals) / len(vals), 4), "count": float(len(vals))}
        for cat, vals in per_cat.items()
    }

    run_res = AblationRunResult(
        run_id=f"eval_{config.value}_{uuid.uuid4().hex[:8]}",
        config=config,
        dataset_name=dataset_name,
        question_count=len(questions),
        executed=True,
        metrics=metrics,
        per_category=per_category_summary,
        notes=f"Executed configuration {config.value} on {dataset_name}",
    )

    db.add(
        EvaluationRunORM(
            run_id=run_res.run_id,
            config=config.value,
            dataset_name=dataset_name,
            question_count=len(questions),
            executed=1,
            result_json=run_res.model_dump_json(),
        )
    )
    db.commit()
    return run_res
