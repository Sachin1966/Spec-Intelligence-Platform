import type {
  AblationRunResult,
  AssistantResponse,
  ChatSessionDetail,
  ChatSessionSummary,
  DocumentPageResponse,
  DocumentRecord,
  GraphStats,
  HealthResponse,
  IngestionJobRecord,
  KGEdge,
  KGNode,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => jsonFetch<HealthResponse>("/api/health"),
  listDocuments: () => jsonFetch<{ documents: DocumentRecord[]; total: number }>("/api/documents"),
  getDocumentPage: (docId: string, page: number) =>
    jsonFetch<DocumentPageResponse>(`/api/documents/${encodeURIComponent(docId)}/pages/${page}`),
  pageImageUrl: (docId: string, page: number) =>
    `${API_BASE}/api/documents/${encodeURIComponent(docId)}/pages/${page}/image`,
  uploadDocuments: (files: FileList) => {
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append("files", f));
    return jsonFetch<DocumentRecord[]>("/api/documents/upload", { method: "POST", body: fd });
  },
  startIngestion: (docIds?: string[]) =>
    jsonFetch<IngestionJobRecord>("/api/ingestion/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_ids: docIds ?? null }),
    }),
  getIngestionStatus: (jobId: string) =>
    jsonFetch<IngestionJobRecord>(`/api/ingestion/${encodeURIComponent(jobId)}/status`),
  askAssistant: (question: string, sessionId?: string | null) =>
    jsonFetch<AssistantResponse>("/api/assistant/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: sessionId ?? null, include_trace: true }),
    }),
  listChatSessions: () => jsonFetch<ChatSessionSummary[]>("/api/assistant/sessions"),
  getChatSession: (sessionId: string) =>
    jsonFetch<ChatSessionDetail>(`/api/assistant/sessions/${encodeURIComponent(sessionId)}`),
  deleteChatSession: (sessionId: string) =>
    jsonFetch<{ status: string }>(`/api/assistant/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
    }),
  graphStats: () => jsonFetch<GraphStats>("/api/graph/stats"),
  graphEntities: (q?: string, nodeType?: string) => {
    const params = new URLSearchParams();
    if (q) params.set("q", q);
    if (nodeType) params.set("node_type", nodeType);
    return jsonFetch<KGNode[]>(`/api/graph/entities?${params.toString()}`);
  },
  graphRelationships: () => jsonFetch<KGEdge[]>("/api/graph/relationships?limit=50"),
  graphQuery: (entityName?: string, nodeType?: string) => {
    const params = new URLSearchParams();
    if (entityName) params.set("entity_name", entityName);
    if (nodeType) params.set("node_type", nodeType);
    params.set("max_hops", "1");
    params.set("limit", "50");
    return jsonFetch<{ nodes: KGNode[]; edges: KGEdge[]; total_nodes_matched: number; total_edges_matched: number }>(
      `/api/graph/query?${params.toString()}`
    );
  },
  evaluationMetrics: () => jsonFetch<AblationRunResult[]>("/api/evaluation/metrics"),
  runEvaluation: (config = "F") =>
    jsonFetch<AblationRunResult>(`/api/evaluation/run?config=${encodeURIComponent(config)}&use_synthetic=false`, {
      method: "POST",
    }),
};
