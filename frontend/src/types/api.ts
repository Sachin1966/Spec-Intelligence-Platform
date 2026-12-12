export interface HealthStats {
  documents: number;
  pages_processed: number;
  elements_extracted: number;
  tables_extracted: number;
  figures_extracted: number;
  chunks_indexed: number;
  last_ingestion_status: string;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  environment: string;
  llm_provider: string;
  vector_backend: string;
  graph_backend: string;
  vision_retrieval_enabled: boolean;
  stats: HealthStats;
}

export interface DocumentRecord {
  doc_id: string;
  title: string;
  filename: string;
  document_revision: string;
  sha256: string;
  page_count: number;
  file_size_bytes: number;
  ingestion_status: string;
  element_count: number;
  table_count: number;
  figure_count: number;
  chunk_count: number;
}

export interface DocumentPageResponse {
  doc_id: string;
  document_revision: string;
  page: number;
  image_path: string | null;
  elements: {
    element_id: string;
    element_type: string;
    section_number?: string;
    section_title?: string;
    text: string;
    extraction_method: string;
    confidence: number;
  }[];
}

export interface IngestionJobRecord {
  job_id: string;
  status: string;
  doc_ids: string[];
  total_pages: number;
  processed_pages: number;
  elements_extracted: number;
  tables_extracted: number;
  figures_extracted: number;
  errors: string[];
  duration_seconds?: number | null;
}

export interface Citation {
  doc_id: string;
  revision: string;
  section?: string | null;
  page: number;
  region: string;
  element_id?: string | null;
  snippet: string;
  verified: boolean;
}

export interface ToolCallRecord {
  step: number;
  tool_name: string;
  arguments: Record<string, unknown>;
  hit_count: number;
  top_score?: number | null;
  duration_ms: number;
  error?: string | null;
  summary: string;
}

export interface AgentTrace {
  trace_id: string;
  question: string;
  category: string;
  plan: string[];
  tool_calls: ToolCallRecord[];
  declined: boolean;
  decline_reason?: string | null;
  tokens_used: number;
  duration_ms: number;
  ablation_config: string;
}

export interface AssistantResponse {
  trace_id: string;
  session_id?: string | null;
  question: string;
  answer: string;
  declined: boolean;
  decline_reason?: string | null;
  category: string;
  citations: Citation[];
  evidence_snippets: Record<string, unknown>[];
  trace?: AgentTrace | null;
}

export interface ChatSessionSummary {
  session_id: string;
  title: string;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ChatMessageRecord {
  message_id: string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  trace_id?: string | null;
  response?: AssistantResponse | null;
  created_at: string;
}

export interface ChatSessionDetail {
  session_id: string;
  title: string;
  messages: ChatMessageRecord[];
}

export interface KGNode {
  node_id: string;
  canonical_name: string;
  node_type: string;
  aliases: string[];
  properties: Record<string, unknown>;
  provenance: { doc_id: string; revision: string; section?: string; page: number; extraction_method: string }[];
}

export interface KGEdge {
  edge_id: string;
  source_id: string;
  target_id: string;
  relation_type: string;
  provenance: { doc_id: string; revision: string; section?: string; page: number; extraction_method: string };
}

export interface GraphStats {
  total_nodes: number;
  total_edges: number;
  rejected_edges: number;
  orphan_nodes: number;
  node_counts_by_type: Record<string, number>;
  edge_counts_by_type: Record<string, number>;
}

export interface AblationRunResult {
  run_id: string;
  config: string;
  dataset_name: string;
  question_count: number;
  executed: boolean;
  metrics: {
    recall_at_10: number;
    mrr: number;
    answer_correctness: number;
    faithfulness: number;
    citation_accuracy: number;
    refusal_accuracy: number;
    p50_latency_ms: number;
    p95_latency_ms: number;
  };
  notes: string;
}
