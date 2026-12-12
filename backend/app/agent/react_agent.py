from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.agent.llm import BaseLLMClient, get_llm_client, relevance_overlap
from app.agent.planner import build_initial_plan, classify_question
from app.agent.reflection import evaluate_evidence
from app.agent.tools import AgentToolset
from app.config import Settings, get_settings
from app.database.models import AgentTraceORM
from app.schemas.agent import (
    AgentTrace,
    AssistantResponse,
    Citation,
    QuestionCategory,
    ReflectionDecision,
    ToolCallRecord,
)
from app.utils.logging import get_logger, set_trace_id
from app.verification.citations import CitationVerifier
from app.verification.claim_verifier import verify_claims_against_evidence

logger = get_logger("agent.react")


class SpecIntelligenceAgent:
    """
    ReAct + Reflection + Citation-Verified Agentic RAG engine.
    Enforces step/tool/token/time guardrails and refuses unsupported queries.
    """

    def __init__(
        self,
        toolset: AgentToolset,
        db: Session,
        llm: Optional[BaseLLMClient] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.toolset = toolset
        self.db = db
        self.settings = settings or get_settings()
        self.llm = llm or get_llm_client(self.settings)
        self.citation_verifier = CitationVerifier(db=db, settings=self.settings)

    def answer(
        self,
        question: str,
        doc_ids: Optional[List[str]] = None,
        ablation_config: str = "F",
        include_trace: bool = True,
        session_id: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> AssistantResponse:
        trace_id = set_trace_id(f"tr_{uuid.uuid4().hex[:10]}")
        t0 = time.perf_counter()

        # Enrich follow-up questions with recent entity/context if pronouns are used
        retrieval_query = question
        if chat_history:
            low_q = f" {question.lower()} "
            if any(p in low_q for p in (" it ", " its ", " that ", " those ", " this timer ", " this test ")):
                prev_users = [m["content"] for m in chat_history if m.get("role") == "user"]
                if prev_users:
                    retrieval_query = f"{prev_users[-1]} {question}"

        category = classify_question(retrieval_query)
        plan, initial_calls = build_initial_plan(retrieval_query, category, doc_ids=doc_ids)

        tool_calls: List[ToolCallRecord] = []
        reflections: List[ReflectionDecision] = []
        evidence_items: List[Dict[str, Any]] = []
        graph_nodes_count = 0
        step_idx = 0
        total_tokens = 0

        # Execute initial plan within guardrails
        for tool_name, args in initial_calls:
            if len(tool_calls) >= self.settings.agent_max_tool_calls:
                break
            if (time.perf_counter() - t0) > self.settings.agent_timeout_seconds:
                break
            step_idx += 1
            out, rec = self.toolset.execute(step_idx, tool_name, args)
            tool_calls.append(rec)
            self._collect_evidence(out, evidence_items)
            graph_nodes_count += len(out.get("nodes", []))

        # Reflection & corrective re-plan loop
        decision = evaluate_evidence(
            step=step_idx,
            question=retrieval_query,
            category=category,
            evidence_items=evidence_items,
            graph_nodes_count=graph_nodes_count,
            steps_remaining=max(0, self.settings.agent_max_steps - step_idx),
        )
        reflections.append(decision)

        if decision.next_action == "retrieve_more" and step_idx < self.settings.agent_max_steps:
            # Corrective step: broaden query or pull parent section / graph neighbors
            step_idx += 1
            broad_args: Dict[str, Any] = {"query": " ".join(retrieval_query.split()[:6]), "k": 10}
            if doc_ids:
                broad_args["doc_ids"] = doc_ids
            out, rec = self.toolset.execute(step_idx, "search_text", broad_args)
            tool_calls.append(rec)
            self._collect_evidence(out, evidence_items)

            decision = evaluate_evidence(
                step=step_idx,
                question=retrieval_query,
                category=category,
                evidence_items=evidence_items,
                graph_nodes_count=graph_nodes_count,
                steps_remaining=0,
            )
            reflections.append(decision)

        # Honest decline if evidence is insufficient or out-of-corpus
        if decision.next_action == "decline" or not evidence_items:
            reason = (
                "; ".join(decision.missing_aspects)
                if decision.missing_aspects
                else "No supporting evidence found in the ingested specification corpus."
            )
            return self._finalize_decline(
                trace_id=trace_id,
                question=question,
                category=category,
                plan=plan,
                tool_calls=tool_calls,
                reflections=reflections,
                reason=reason,
                t0=t0,
                ablation_config=ablation_config,
                include_trace=include_trace,
                session_id=session_id,
            )

        # Synthesize answer strictly from collected evidence
        system_prompt = (
            "You are Spec Intelligence, an engineering specification assistant. "
            "Answer ONLY using the provided evidence snippets. Never use outside knowledge. "
            "Cite every factual claim using [doc_id | revision | Section X | Page Y | region]."
        )
        ev_lines = []
        for ev in evidence_items[:8]:
            sec = f"Section {ev.get('section')}" if ev.get("section") else "Section N/A"
            tag = f"[{ev.get('doc_id')} | {ev.get('revision')} | {sec} | Page {ev.get('page')} | {ev.get('region')}]"
            ev_lines.append(f"- {tag}: {ev.get('text')}")
        history_block = ""
        if chat_history:
            recent = chat_history[-6:]
            history_block = "Conversation History:\n" + "\n".join(
                f"{m['role'].upper()}: {m['content'][:300]}" for m in recent
            ) + "\n\n"
        user_prompt = f"{history_block}Question: {question}\n\nEvidence:\n" + "\n".join(ev_lines)

        raw_answer, tokens = self.llm.generate(system_prompt, user_prompt)
        total_tokens += tokens

        if raw_answer.strip() == "INSUFFICIENT_EVIDENCE" or relevance_overlap(retrieval_query, [raw_answer]) < 0.15:
            return self._finalize_decline(
                trace_id=trace_id,
                question=question,
                category=category,
                plan=plan,
                tool_calls=tool_calls,
                reflections=reflections,
                reason="Generated response lacked sufficient grounding in the retrieved evidence.",
                t0=t0,
                ablation_config=ablation_config,
                include_trace=include_trace,
                session_id=session_id,
            )

        # Claim-level & citation verification
        claim_verifs, verified_answer = verify_claims_against_evidence(raw_answer, evidence_items)
        raw_citations: List[Citation] = []
        for cv in claim_verifs:
            if cv.supported:
                raw_citations.extend(cv.citations)

        verified_citations = self.citation_verifier.verify_all(raw_citations)
        # Deduplicate citations
        seen_cits = set()
        unique_citations: List[Citation] = []
        for c in verified_citations:
            key = (c.doc_id, c.page, c.region)
            if key not in seen_cits:
                seen_cits.add(key)
                unique_citations.append(c)

        if not verified_answer:
            return self._finalize_decline(
                trace_id=trace_id,
                question=question,
                category=category,
                plan=plan,
                tool_calls=tool_calls,
                reflections=reflections,
                reason="All candidate claims failed claim-level evidence verification.",
                t0=t0,
                ablation_config=ablation_config,
                include_trace=include_trace,
                session_id=session_id,
            )

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = AgentTrace(
            trace_id=trace_id,
            question=question,
            category=category,
            plan=plan,
            tool_calls=tool_calls,
            reflections=reflections,
            claim_verifications=claim_verifs,
            citations=unique_citations,
            declined=False,
            tokens_used=total_tokens,
            duration_ms=duration_ms,
            ablation_config=ablation_config,
        )
        self._persist_trace(trace)

        return AssistantResponse(
            trace_id=trace_id,
            session_id=session_id,
            question=question,
            answer=verified_answer,
            declined=False,
            category=category,
            citations=unique_citations,
            evidence_snippets=evidence_items[:6],
            trace=trace if include_trace else None,
        )

    def _collect_evidence(self, tool_output: Dict[str, Any], evidence_items: List[Dict[str, Any]]) -> None:
        seen_keys = {(e.get("doc_id"), e.get("page"), str(e.get("text", ""))[:80]) for e in evidence_items}
        for hit in tool_output.get("hits", []):
            k = (hit.get("doc_id"), hit.get("page"), str(hit.get("text", ""))[:80])
            if k not in seen_keys:
                seen_keys.add(k)
                evidence_items.append(hit)
        for elem in tool_output.get("elements", []):
            k = (elem.get("doc_id"), elem.get("page"), str(elem.get("text", ""))[:80])
            if k not in seen_keys:
                seen_keys.add(k)
                evidence_items.append(elem)

    def _finalize_decline(
        self,
        trace_id: str,
        question: str,
        category: QuestionCategory,
        plan: List[str],
        tool_calls: List[ToolCallRecord],
        reflections: List[ReflectionDecision],
        reason: str,
        t0: float,
        ablation_config: str,
        include_trace: bool,
        session_id: Optional[str] = None,
    ) -> AssistantResponse:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        searched = ", ".join(f"{tc.tool_name}({tc.hit_count} hits)" for tc in tool_calls) or "no tools"
        decline_msg = (
            f"I cannot answer this question from the available specification corpus. "
            f"Reason: {reason}. Searched via: {searched}."
        )
        trace = AgentTrace(
            trace_id=trace_id,
            question=question,
            category=category,
            plan=plan,
            tool_calls=tool_calls,
            reflections=reflections,
            declined=True,
            decline_reason=reason,
            duration_ms=duration_ms,
            ablation_config=ablation_config,
        )
        self._persist_trace(trace)
        return AssistantResponse(
            trace_id=trace_id,
            session_id=session_id,
            question=question,
            answer=decline_msg,
            declined=True,
            decline_reason=reason,
            category=category,
            citations=[],
            evidence_snippets=[],
            trace=trace if include_trace else None,
        )

    def _persist_trace(self, trace: AgentTrace) -> None:
        orm = AgentTraceORM(
            trace_id=trace.trace_id,
            question=trace.question,
            category=trace.category.value,
            ablation_config=trace.ablation_config,
            declined=1 if trace.declined else 0,
            trace_json=trace.model_dump_json(),
        )
        self.db.merge(orm)
        self.db.commit()
