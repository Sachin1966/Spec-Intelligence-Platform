from __future__ import annotations

import re
from typing import Dict, List, Tuple

from app.retrieval.bm25 import tokenize_engineering_text
from app.schemas.agent import Citation, ClaimVerification


def split_into_claims(answer_text: str) -> List[str]:
    """Split an answer into individual factual sentences/claims."""
    raw = re.split(r"(?<=[.!?])\s+|\n+", answer_text.strip())
    return [s.strip() for s in raw if len(s.strip()) > 10]


def verify_claims_against_evidence(
    answer_text: str,
    evidence_items: List[Dict[str, object]],
    min_overlap_ratio: float = 0.25,
) -> Tuple[List[ClaimVerification], str]:
    """
    Verify each factual claim against retrieved evidence snippets.
    Unsupported claims are dropped from the verified answer.
    """
    claims = split_into_claims(answer_text)
    verifications: List[ClaimVerification] = []
    supported_claims: List[str] = []

    for claim in claims:
        # Strip inline citation tags before token comparison
        clean_claim = re.sub(r"\[[^\]]+\]", "", claim).strip()
        c_tokens = set(tokenize_engineering_text(clean_claim))
        if not c_tokens:
            continue

        best_ev = None
        best_ratio = 0.0
        for ev in evidence_items:
            ev_text = str(ev.get("text", ""))
            ev_tokens = set(tokenize_engineering_text(ev_text))
            if not ev_tokens:
                continue
            overlap = len(c_tokens & ev_tokens) / max(len(c_tokens), 1)
            if overlap > best_ratio:
                best_ratio = overlap
                best_ev = ev

        is_supported = best_ratio >= min_overlap_ratio and best_ev is not None
        cits: List[Citation] = []
        if is_supported and best_ev is not None:
            cits.append(
                Citation(
                    doc_id=str(best_ev.get("doc_id", "unknown")),
                    revision=str(best_ev.get("revision", "unknown")),
                    section=best_ev.get("section"),  # type: ignore
                    page=int(best_ev.get("page", 1)),  # type: ignore
                    region=str(best_ev.get("region", "paragraph")),
                    element_id=best_ev.get("element_id"),  # type: ignore
                    snippet=str(best_ev.get("text", ""))[:200],
                    verified=bool(best_ev.get("verified", True)),
                )
            )
            supported_claims.append(claim)

        verifications.append(
            ClaimVerification(
                claim=clean_claim,
                supported=is_supported,
                citations=cits,
                reason=f"token_overlap={best_ratio:.2f}" if is_supported else f"insufficient_evidence(overlap={best_ratio:.2f})",
            )
        )

    verified_answer = " ".join(supported_claims).strip()
    return verifications, verified_answer
