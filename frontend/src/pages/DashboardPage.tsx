import type { GraphStats, HealthResponse } from "../types/api";

interface Props {
  health: HealthResponse | null;
  graphStats: GraphStats | null;
}

export function DashboardPage({ health, graphStats }: Props) {
  return (
    <>
      <div className="grid">
        <div className="card">
          <div className="card-label">Documents</div>
          <div className="card-value">{health?.stats.documents ?? "—"}</div>
        </div>
        <div className="card">
          <div className="card-label">Pages Processed</div>
          <div className="card-value">{health?.stats.pages_processed ?? "—"}</div>
        </div>
        <div className="card">
          <div className="card-label">Extracted Elements</div>
          <div className="card-value">{health?.stats.elements_extracted ?? "—"}</div>
        </div>
        <div className="card">
          <div className="card-label">Tables Stitched</div>
          <div className="card-value">{health?.stats.tables_extracted ?? "—"}</div>
        </div>
        <div className="card">
          <div className="card-label">Figures Extracted</div>
          <div className="card-value">{health?.stats.figures_extracted ?? "—"}</div>
        </div>
        <div className="card">
          <div className="card-label">Indexed Chunks</div>
          <div className="card-value">{health?.stats.chunks_indexed ?? "—"}</div>
        </div>
        <div className="card">
          <div className="card-label">KG Nodes</div>
          <div className="card-value">{graphStats?.total_nodes ?? "—"}</div>
        </div>
        <div className="card">
          <div className="card-label">KG Relationships</div>
          <div className="card-value">{graphStats?.total_edges ?? "—"}</div>
        </div>
      </div>

      <div className="card">
        <div className="card-label">Runtime Configuration & Status</div>
        <div className="meta-row">
          <span>LLM Provider: <strong>{health?.llm_provider ?? "—"}</strong></span>
          <span>Vector Store: <strong>{health?.vector_backend ?? "—"}</strong></span>
          <span>Graph Store: <strong>{health?.graph_backend ?? "—"}</strong></span>
          <span>Vision Retrieval: <strong>{health?.vision_retrieval_enabled ? "Enabled" : "Modular / Fallback"}</strong></span>
          <span>Last Ingestion: <strong>{health?.stats.last_ingestion_status ?? "none"}</strong></span>
        </div>
      </div>
    </>
  );
}
