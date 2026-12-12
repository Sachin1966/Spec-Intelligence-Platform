from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class QuestionCategory(str, Enum):
    SIMPLE_FACTUAL = "simple_factual"
    EXACT_IDENTIFIER = "exact_identifier"
    TABLE_BASED = "table_based"
    FIGURE_BASED = "figure_based"
    MULTI_HOP = "multi_hop"
    CROSS_DOCUMENT = "cross_document"
    REVISION_COMPARISON = "revision_comparison"
    UNSUPPORTED = "unsupported"


class Citation(BaseModel):
    """[Document ID | Revision | Section | Page | Region]"""

    doc_id: str
    revision: str
    section: Optional[str] = None
    page: int
    region: str  # e.g. "Table 6.8", "Figure 8.12", "bbox(72.0,140.0,520.0,260.0)"
    element_id: Optional[str] = None
    snippet: str = ""
    verified: bool = False

    def format_tag(self) -> str:
        sec = f"Section {self.section}" if self.section else "Section N/A"
        return f"[{self.doc_id} | {self.revision} | {sec} | Page {self.page} | {self.region}]"


class ClaimVerification(BaseModel):
    claim: str
    supported: bool
    citations: List[Citation] = Field(default_factory=list)
    reason: str = ""


class ToolCallRecord(BaseModel):
    step: int
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    hit_count: int = 0
    top_score: Optional[float] = None
    duration_ms: float = 0.0
    error: Optional[str] = None
    summary: str = ""


class ReflectionDecision(BaseModel):
    step: int
    is_sufficient: bool
    missing_aspects: List[str] = Field(default_factory=list)
    contradictions_found: List[str] = Field(default_factory=list)
    next_action: str  # answer | retrieve_more | decline


class AgentTrace(BaseModel):
    trace_id: str
    question: str
    category: QuestionCategory
    plan: List[str] = Field(default_factory=list)
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    reflections: List[ReflectionDecision] = Field(default_factory=list)
    claim_verifications: List[ClaimVerification] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    declined: bool = False
    decline_reason: Optional[str] = None
    tokens_used: int = 0
    duration_ms: float = 0.0
    ablation_config: str = "F"


class AssistantRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    session_id: Optional[str] = None
    doc_ids: Optional[List[str]] = None
    ablation_config: str = "F"
    include_trace: bool = True


class AssistantResponse(BaseModel):
    trace_id: str
    session_id: Optional[str] = None
    question: str
    answer: str
    declined: bool = False
    decline_reason: Optional[str] = None
    category: QuestionCategory
    citations: List[Citation] = Field(default_factory=list)
    evidence_snippets: List[Dict[str, Any]] = Field(default_factory=list)
    trace: Optional[AgentTrace] = None


class ChatMessageRecord(BaseModel):
    message_id: str
    session_id: str
    role: str
    content: str
    trace_id: Optional[str] = None
    response: Optional[AssistantResponse] = None
    created_at: str


class ChatSessionSummary(BaseModel):
    session_id: str
    title: str
    message_count: int = 0
    created_at: str
    updated_at: str


class ChatSessionDetail(BaseModel):
    session_id: str
    title: str
    messages: List[ChatMessageRecord] = Field(default_factory=list)
