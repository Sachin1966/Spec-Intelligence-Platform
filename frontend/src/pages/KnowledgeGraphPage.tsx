import { useEffect, useState } from "react";
import { api } from "../services/api";
import type { GraphStats, KGEdge, KGNode } from "../types/api";

export function KnowledgeGraphPage() {
  const [query, setQuery] = useState("");
  const [nodeType, setNodeType] = useState("");
  const [stats, setStats] = useState<GraphStats | null>(null);
  const [nodes, setNodes] = useState<KGNode[]>([]);
  const [edges, setEdges] = useState<KGEdge[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadGraph(q?: string, nt?: string) {
    setLoading(true);
    setError(null);
    try {
      const statsPromise = api.graphStats().then(setStats);
      if ((q && q.trim()) || nt) {
        const res = await api.graphQuery(q?.trim() || undefined, nt || undefined);
        setNodes(res.nodes);
        setEdges(res.edges);
      } else {
        const [ents, rels] = await Promise.all([api.graphEntities(), api.graphRelationships()]);
        setNodes(ents);
        setEdges(rels);
      }
      await statsPromise;
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadGraph();
  }, []);

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    loadGraph(query, nodeType);
  }

  return (
    <div className="stack">
      <form className="card form-row" onSubmit={handleSubmit}>
        <input
          className="input"
          placeholder="Search entities (e.g. tSenderResponse, PE_SRC_Ready, TEST.PD)..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <select
          className="input select"
          value={nodeType}
          onChange={(e) => {
            const val = e.target.value;
            setNodeType(val);
            loadGraph(query, val);
          }}
        >
          <option value="">All Node Types</option>
          {["Document", "Section", "Table", "Figure", "Message", "State", "Timer", "Counter", "TestCase", "Signal", "Requirement"].map((t) => (
            <option key={t} value={t}>{t}</option>
          ))}
        </select>
        <button className="btn primary" type="submit" disabled={loading}>
          {loading ? "Searching..." : "Search"}
        </button>
      </form>

      {error && <div className="card alert-err">{error}</div>}

      {stats && (
        <div className="card meta-row">
          <span>Nodes: <strong>{stats.total_nodes}</strong></span>
          <span>Edges: <strong>{stats.total_edges}</strong></span>
          <span>Rejected Edges: <strong>{stats.rejected_edges}</strong></span>
          <span>Orphan Nodes: <strong>{stats.orphan_nodes}</strong></span>
        </div>
      )}

      <div className="split-grid">
        <div className="card">
          <div className="card-label">Entities ({nodes.length})</div>
          <div className="stack-sm">
            {!loading && nodes.length === 0 && (
              <p className="muted-sm">No matching entities found for this filter.</p>
            )}
            {nodes.map((n) => (
              <div key={n.node_id} className="subcard">
                <div className="card-header">
                  <strong>{n.canonical_name}</strong>
                  <span className="pill">{n.node_type}</span>
                </div>
                {n.provenance[0] && (
                  <div className="muted-sm">
                    {n.provenance[0].doc_id} · {n.provenance[0].revision} · p.{n.provenance[0].page} ({n.provenance[0].extraction_method})
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>

        <div className="card">
          <div className="card-label">Relationships ({edges.length})</div>
          <div className="stack-sm">
            {!loading && edges.length === 0 && (
              <p className="muted-sm">No matching relationships found.</p>
            )}
            {edges.map((e) => (
              <div key={e.edge_id} className="subcard mono-sm">
                {e.source_id} —[<strong>{e.relation_type}</strong>]→ {e.target_id}
                <div className="muted-sm">
                  {e.provenance.doc_id} p.{e.provenance.page} ({e.provenance.extraction_method})
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
