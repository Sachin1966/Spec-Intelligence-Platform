import { useEffect, useState } from "react";
import { api } from "../services/api";
import type { ChatMessageRecord, ChatSessionSummary } from "../types/api";

export function AssistantPage() {
  const [sessions, setSessions] = useState<ChatSessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessageRecord[]>([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function refreshSessions() {
    try {
      const list = await api.listChatSessions();
      setSessions(list);
    } catch {
      // Ignore initial empty/offline session fetch
    }
  }

  useEffect(() => {
    refreshSessions();
  }, []);

  async function openSession(sessionId: string) {
    setError(null);
    try {
      const detail = await api.getChatSession(sessionId);
      setActiveSessionId(detail.session_id);
      setMessages(detail.messages);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  function startNewChat() {
    setActiveSessionId(null);
    setMessages([]);
    setError(null);
  }

  async function handleDeleteSession(e: React.MouseEvent, sessionId: string) {
    e.stopPropagation();
    try {
      await api.deleteChatSession(sessionId);
      if (activeSessionId === sessionId) {
        startNewChat();
      }
      refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleAsk(e: React.FormEvent) {
    e.preventDefault();
    const q = question.trim();
    if (!q) return;
    setLoading(true);
    setError(null);
    setQuestion("");

    const optimisticUser: ChatMessageRecord = {
      message_id: `tmp_u_${Date.now()}`,
      session_id: activeSessionId ?? "new",
      role: "user",
      content: q,
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticUser]);

    try {
      const res = await api.askAssistant(q, activeSessionId);
      const sid = res.session_id ?? activeSessionId;
      if (sid) {
        setActiveSessionId(sid);
        await openSession(sid);
      } else {
        setMessages((prev) => [
          ...prev,
          {
            message_id: `tmp_a_${Date.now()}`,
            session_id: "new",
            role: "assistant",
            content: res.answer,
            trace_id: res.trace_id,
            response: res,
            created_at: new Date().toISOString(),
          },
        ]);
      }
      refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="split-grid">
      <div className="card">
        <div className="card-header" style={{ marginBottom: "0.75rem" }}>
          <div className="card-label">Conversations ({sessions.length})</div>
          <button className="btn primary" type="button" onClick={startNewChat}>
            + New Chat
          </button>
        </div>
        <div className="stack-sm">
          {sessions.length === 0 && (
            <p className="muted-sm">No previous conversations yet. Ask a question to start one.</p>
          )}
          {sessions.map((s) => (
            <div
              key={s.session_id}
              className={`list-item ${activeSessionId === s.session_id ? "active" : ""}`}
              onClick={() => openSession(s.session_id)}
              style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem" }}
            >
              <div style={{ overflow: "hidden" }}>
                <div style={{ whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                  <strong>{s.title}</strong>
                </div>
                <div className="muted-sm">{s.message_count} messages</div>
              </div>
              <button
                className="btn"
                type="button"
                title="Delete conversation"
                onClick={(e) => handleDeleteSession(e, s.session_id)}
                style={{ padding: "0.2rem 0.45rem", fontSize: "0.75rem" }}
              >
                ×
              </button>
            </div>
          ))}
        </div>
      </div>

      <div className="stack">
        <form className="card form-row" onSubmit={handleAsk}>
          <input
            className="input"
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder={
              activeSessionId
                ? "Ask a follow-up question in this conversation..."
                : "Ask an engineering question (e.g. What does PS_RDY signal?)..."
            }
          />
          <button className="btn primary" type="submit" disabled={loading}>
            {loading ? "Reasoning..." : "Ask Agent"}
          </button>
        </form>

        {error && <div className="card alert-err">{error}</div>}

        {messages.length === 0 && !loading && (
          <div className="card">
            <div className="card-label">Multi-Turn Agentic RAG</div>
            <p className="muted-sm" style={{ marginTop: "0.5rem" }}>
              Start a new conversation or select a previous chat on the left to review past answers,
              verified citations, and continue with follow-up questions.
            </p>
          </div>
        )}

        {messages.map((m) =>
          m.role === "user" ? (
            <div key={m.message_id} className="card" style={{ borderColor: "var(--accent)" }}>
              <div className="card-label">Engineer Question</div>
              <p className="answer-body" style={{ marginTop: "0.4rem" }}>{m.content}</p>
            </div>
          ) : (
            <div key={m.message_id} className="stack-sm" style={{ marginTop: 0 }}>
              <div className={`card ${m.response?.declined ? "alert-warn" : ""}`}>
                <div className="card-header">
                  <span className="card-label">
                    {m.response?.declined ? "Honest Decline (Unsupported)" : "Verified Answer"}
                    {m.response?.category ? ` · Category: ${m.response.category}` : ""}
                  </span>
                  {m.trace_id && <span className="mono">trace: {m.trace_id}</span>}
                </div>
                <p className="answer-body">{m.content}</p>
              </div>

              {m.response && m.response.citations.length > 0 && (
                <div className="card">
                  <div className="card-label">Citations ({m.response.citations.length})</div>
                  <div className="stack-sm">
                    {m.response.citations.map((c, i) => (
                      <div key={i} className="subcard">
                        <div className="card-header">
                          <span className="mono">
                            [{c.doc_id} | {c.revision} | {c.section ? `Section ${c.section}` : "Section N/A"} | Page {c.page} | {c.region}]
                          </span>
                          <span className={`pill ${c.verified ? "ok" : "warn"}`}>
                            {c.verified ? "Verified" : "Unverified"}
                          </span>
                        </div>
                        {c.snippet && <p className="muted-sm">{c.snippet}</p>}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {m.response?.trace && (
                <div className="card">
                  <div className="card-label">
                    Agent Execution Trace ({m.response.trace.duration_ms} ms · {m.response.trace.tool_calls.length} tool calls)
                  </div>
                  <div className="stack-sm">
                    {m.response.trace.tool_calls.map((tc) => (
                      <div key={tc.step} className="subcard mono-sm">
                        Step {tc.step}: <strong>{tc.tool_name}</strong>({JSON.stringify(tc.arguments)}) → {tc.hit_count} hits ({tc.duration_ms} ms)
                        {tc.error && <span className="err-text"> · Error: {tc.error}</span>}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )
        )}
      </div>
    </div>
  );
}
