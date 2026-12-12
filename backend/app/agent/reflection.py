from __future__ import annotations

from typing import Dict, List

from app.agent.llm import relevance_overlap
from app.schemas.agent import QuestionCategory, ReflectionDecision


def evaluate_evidence(
    step: int,
    question: str,
    category: QuestionCategory,
    evidence_items: List[Dict[str, object]],
    graph_nodes_count: int = 0,
    steps_remaining: int = 3,
) -> ReflectionDecision:
    """
    Evaluate whether gathered evidence is sufficient, missing parts, or out-of-corpus.
    """
    texts = [str(ev.get("text", "")) for ev in evidence_items if ev.get("text")]
    overlap = relevance_overlap(question, texts)

    if not texts or overlap < 0.25:
        if steps_remaining > 0 and category != QuestionCategory.UNSUPPORTED:
            return ReflectionDecision(
                step=step,
                is_sufficient=False,
                missing_aspects=[f"Low query-evidence overlap ({overlap:.2f})"],
                next_action="retrieve_more",
            )
        return ReflectionDecision(
            step=step,
            is_sufficient=False,
            missing_aspects=[f"Corpus does not contain supporting evidence (overlap={overlap:.2f})"],
            next_action="decline",
        )

    # Check multi-hop cross-document coverage
    docs_seen = {str(ev.get("doc_id")) for ev in evidence_items if ev.get("doc_id")}
    if category in {QuestionCategory.MULTI_HOP, QuestionCategory.CROSS_DOCUMENT} and len(docs_seen) < 2 and steps_remaining > 0 and graph_nodes_count == 0:
        return ReflectionDecision(
            step=step,
            is_sufficient=False,
            missing_aspects=["Multi-hop question has evidence from only 1 document; need cross-document/graph hop"],
            next_action="retrieve_more",
        )

    return ReflectionDecision(
        step=step,
        is_sufficient=True,
        missing_aspects=[],
        next_action="answer",
    )
