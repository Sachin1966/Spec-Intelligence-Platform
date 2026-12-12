from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from app.schemas.agent import QuestionCategory

_EXACT_ID_RE = re.compile(r"\b(t[A-Z][A-Za-z0-9_]+|n[A-Z][A-Za-z0-9_]+|PE_[A-Za-z0-9_]+|PRL_[A-Za-z0-9_]+|TEST\.[A-Z0-9.#]+|TD(?:\.| )\d+(?:\.\d+)+)\b")
_OUT_OF_CORPUS_HINTS = ("wi-fi", "wifi", "802.11be", "bluetooth", "zigbee", "5g nr", "lte")


def classify_question(question: str) -> QuestionCategory:
    low = question.lower()
    if any(h in low for h in _OUT_OF_CORPUS_HINTS):
        return QuestionCategory.UNSUPPORTED
    if any(w in low for w in ("revision", "older", "ecn", "reorganization", "superseded", "redline")):
        return QuestionCategory.REVISION_COMPARISON
    if any(w in low for w in ("compare", "differ", "versus", "vs ")):
        return QuestionCategory.CROSS_DOCUMENT
    if any(w in low for w in ("compliance test", "functional test", "which test", "which timer", "and where is it defined")):
        return QuestionCategory.MULTI_HOP
    if any(w in low for w in ("diagram", "figure", "state machine", "timing diagram", "waveform", "pid")):
        return QuestionCategory.FIGURE_BASED
    if any(w in low for w in ("table", "bit position", "min", "max", "minimum", "maximum", "values")):
        return QuestionCategory.TABLE_BASED
    if _EXACT_ID_RE.search(question):
        return QuestionCategory.EXACT_IDENTIFIER
    return QuestionCategory.SIMPLE_FACTUAL


def build_initial_plan(question: str, category: QuestionCategory, doc_ids: List[str] | None = None) -> Tuple[List[str], List[Tuple[str, Dict[str, Any]]]]:
    """Return human-readable plan steps and initial (tool_name, args) calls."""
    base_filters = {"doc_ids": doc_ids} if doc_ids else {}
    ids = _EXACT_ID_RE.findall(question)

    if category == QuestionCategory.UNSUPPORTED:
        return (
            ["Verify whether any corpus documents match the query via hybrid search", "Decline if no supporting evidence exists"],
            [("search_text", {"query": question, "k": 5, **base_filters})],
        )

    if category in {QuestionCategory.MULTI_HOP, QuestionCategory.CROSS_DOCUMENT, QuestionCategory.EXACT_IDENTIFIER}:
        plan = [
            "Search hybrid text index for primary evidence and identifiers",
            "Query knowledge graph to resolve entities and cross-document links",
        ]
        calls: List[Tuple[str, Dict[str, Any]]] = [
            ("search_text", {"query": question, "k": 8, **base_filters}),
        ]
        if ids:
            calls.append(("resolve_entity", {"name": ids[0]}))
            calls.append(("graph_query", {"entity_name": ids[0], "max_hops": 2}))
        else:
            calls.append(("graph_query", {"entity_name": question.split()[0], "max_hops": 2}))
        return plan, calls

    if category == QuestionCategory.FIGURE_BASED:
        return (
            ["Search text index for figure captions and descriptions", "Search page images via visual retrieval"],
            [
                ("search_text", {"query": question, "k": 6, **base_filters}),
                ("search_pages", {"query": question, "k": 3}),
            ],
        )

    return (
        ["Retrieve relevant passages and tables via hybrid search"],
        [("search_text", {"query": question, "k": 8, **base_filters})],
    )
