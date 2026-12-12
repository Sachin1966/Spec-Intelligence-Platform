from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from typing import AsyncGenerator, Dict, List, Tuple

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from app.agent.react_agent import SpecIntelligenceAgent
from app.agent.tools import AgentToolset
from app.config import get_settings
from app.database.models import AgentTraceORM, ChatMessageORM, ChatSessionORM
from app.database.session import get_db
from app.knowledge_graph.graph_store import NetworkXGraphStore
from app.multimodal.visual_retrieval import VisualPageIndex
from app.retrieval.hybrid import HybridRetriever
from app.schemas.agent import (
    AgentTrace,
    AssistantRequest,
    AssistantResponse,
    ChatMessageRecord,
    ChatSessionDetail,
    ChatSessionSummary,
)

router = APIRouter(prefix="/api/assistant", tags=["assistant"])


@lru_cache(maxsize=1)
def _load_cached_deps(indexes_dir: str, graph_dir: str, use_hashing: bool) -> Tuple[HybridRetriever, NetworkXGraphStore, VisualPageIndex]:
    retriever = HybridRetriever(use_hashing_fallback=use_hashing)
    retriever.load(get_settings().indexes_dir)

    kg = NetworkXGraphStore()
    kg.load(get_settings().graph_dir)

    vindex = VisualPageIndex()
    vindex.load(get_settings().indexes_dir)
    return retriever, kg, vindex


def _build_agent(db: Session) -> SpecIntelligenceAgent:
    settings = get_settings()
    retriever, kg, vindex = _load_cached_deps(
        str(settings.indexes_dir),
        str(settings.graph_dir),
        settings.embedding_model == "hashing",
    )
    toolset = AgentToolset(retriever=retriever, graph_store=kg, visual_index=vindex, settings=settings)
    return SpecIntelligenceAgent(toolset=toolset, db=db, settings=settings)


def _ensure_session_and_history(db: Session, req: AssistantRequest) -> Tuple[str, List[Dict[str, str]]]:
    now = datetime.now(timezone.utc)
    session_id = req.session_id
    history: List[Dict[str, str]] = []

    if session_id:
        sess = db.get(ChatSessionORM, session_id)
        if sess is None:
            sess = ChatSessionORM(session_id=session_id, title=req.question[:80], created_at=now, updated_at=now)
            db.add(sess)
        else:
            sess.updated_at = now
            prev_msgs = db.scalars(
                select(ChatMessageORM)
                .where(ChatMessageORM.session_id == session_id)
                .order_by(ChatMessageORM.created_at.asc())
            ).all()
            history = [{"role": m.role, "content": m.content} for m in prev_msgs]
    else:
        session_id = f"chat_{uuid.uuid4().hex[:10]}"
        sess = ChatSessionORM(session_id=session_id, title=req.question[:80], created_at=now, updated_at=now)
        db.add(sess)

    db.commit()
    return session_id, history


def _persist_turn(db: Session, session_id: str, question: str, resp: AssistantResponse) -> None:
    now = datetime.now(timezone.utc)
    db.add(
        ChatMessageORM(
            message_id=f"msg_{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            role="user",
            content=question,
            created_at=now,
        )
    )
    db.add(
        ChatMessageORM(
            message_id=f"msg_{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            role="assistant",
            content=resp.answer,
            trace_id=resp.trace_id,
            response_json=resp.model_dump_json(),
            created_at=now,
        )
    )
    sess = db.get(ChatSessionORM, session_id)
    if sess:
        sess.updated_at = now
    db.commit()


@router.post("/ask", response_model=AssistantResponse)
def ask_assistant(req: AssistantRequest, db: Session = Depends(get_db)) -> AssistantResponse:
    session_id, history = _ensure_session_and_history(db, req)
    agent = _build_agent(db)
    resp = agent.answer(
        question=req.question,
        doc_ids=req.doc_ids,
        ablation_config=req.ablation_config,
        include_trace=req.include_trace,
        session_id=session_id,
        chat_history=history,
    )
    _persist_turn(db, session_id, req.question, resp)
    return resp


@router.post("/ask/stream")
async def ask_assistant_stream(req: AssistantRequest, db: Session = Depends(get_db)) -> EventSourceResponse:
    session_id, history = _ensure_session_and_history(db, req)
    agent = _build_agent(db)
    resp = agent.answer(
        question=req.question,
        doc_ids=req.doc_ids,
        ablation_config=req.ablation_config,
        include_trace=True,
        session_id=session_id,
        chat_history=history,
    )
    _persist_turn(db, session_id, req.question, resp)

    async def event_gen() -> AsyncGenerator[dict, None]:
        if resp.trace:
            yield {"event": "plan", "data": json.dumps({"category": resp.category.value, "plan": resp.trace.plan})}
            for tc in resp.trace.tool_calls:
                yield {"event": "tool", "data": tc.model_dump_json()}
        yield {"event": "answer", "data": resp.model_dump_json()}

    return EventSourceResponse(event_gen())


@router.get("/sessions", response_model=List[ChatSessionSummary])
def list_chat_sessions(db: Session = Depends(get_db)) -> List[ChatSessionSummary]:
    sessions = db.scalars(select(ChatSessionORM).order_by(ChatSessionORM.updated_at.desc())).all()
    out: List[ChatSessionSummary] = []
    for s in sessions:
        count = db.scalar(
            select(func.count()).select_from(ChatMessageORM).where(ChatMessageORM.session_id == s.session_id)
        ) or 0
        out.append(
            ChatSessionSummary(
                session_id=s.session_id,
                title=s.title,
                message_count=count,
                created_at=s.created_at.isoformat(),
                updated_at=s.updated_at.isoformat(),
            )
        )
    return out


@router.get("/sessions/{session_id}", response_model=ChatSessionDetail)
def get_chat_session(session_id: str, db: Session = Depends(get_db)) -> ChatSessionDetail:
    sess = db.get(ChatSessionORM, session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    msgs = db.scalars(
        select(ChatMessageORM)
        .where(ChatMessageORM.session_id == session_id)
        .order_by(ChatMessageORM.created_at.asc())
    ).all()
    records: List[ChatMessageRecord] = []
    for m in msgs:
        parsed_resp = AssistantResponse.model_validate_json(m.response_json) if m.response_json else None
        records.append(
            ChatMessageRecord(
                message_id=m.message_id,
                session_id=m.session_id,
                role=m.role,
                content=m.content,
                trace_id=m.trace_id,
                response=parsed_resp,
                created_at=m.created_at.isoformat(),
            )
        )
    return ChatSessionDetail(session_id=sess.session_id, title=sess.title, messages=records)


@router.delete("/sessions/{session_id}")
def delete_chat_session(session_id: str, db: Session = Depends(get_db)) -> Dict[str, str]:
    sess = db.get(ChatSessionORM, session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    db.query(ChatMessageORM).filter(ChatMessageORM.session_id == session_id).delete()
    db.delete(sess)
    db.commit()
    return {"status": "deleted", "session_id": session_id}


@router.get("/trace/{trace_id}", response_model=AgentTrace)
def get_trace(trace_id: str, db: Session = Depends(get_db)) -> AgentTrace:
    orm = db.get(AgentTraceORM, trace_id)
    if orm is None:
        raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found")
    return AgentTrace.model_validate_json(orm.trace_json)
