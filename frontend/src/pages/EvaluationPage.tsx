import { useEffect, useState } from "react";
import { api } from "../services/api";
import type { AblationRunResult } from "../types/api";

export function EvaluationPage() {
  const [runs, setRuns] = useState<AblationRunResult[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function refresh() {
    api.evaluationMetrics().then(setRuns).catch((e) => setError(e.message));
  }

  useEffect(() => {
    refresh();
  }, []);

  async function handleRun(config: string) {
    setRunning(true);
    setError(null);
    try {
      await api.runEvaluation(config);
      refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="stack">
      <div className="card card-header">
        <div>
          <div className="card-label">Ablation Configurations A–F</div>
          <p className="muted-sm">Run reproducible benchmarks over the evaluation dataset.</p>
        </div>
        <div className="btn-group">
          {["A", "B", "C", "D", "E", "F"].map((cfg) => (
            <button key={cfg} className="btn primary" disabled={running} onClick={() => handleRun(cfg)}>
              Run {cfg}
            </button>
          ))}
        </div>
      </div>

      {error && <div className="card alert-err">{error}</div>}

      <div className="card">
        <div className="card-label">Measured Evaluation Runs ({runs.length})</div>
        {runs.length === 0 ? (
          <p className="muted-sm" style={{ marginTop: "0.5rem" }}>No evaluation runs recorded yet.</p>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>Config</th>
                <th>Dataset</th>
                <th>Questions</th>
                <th>Recall@10</th>
                <th>MRR</th>
                <th>Correctness</th>
                <th>Faithfulness</th>
                <th>Citation Acc</th>
                <th>Refusal Acc</th>
                <th>p50 (ms)</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.run_id}>
                  <td><strong>{r.config}</strong></td>
                  <td>{r.dataset_name}</td>
                  <td>{r.question_count}</td>
                  <td>{(r.metrics.recall_at_10 * 100).toFixed(1)}%</td>
                  <td>{r.metrics.mrr.toFixed(3)}</td>
                  <td>{(r.metrics.answer_correctness * 100).toFixed(1)}%</td>
                  <td>{(r.metrics.faithfulness * 100).toFixed(1)}%</td>
                  <td>{(r.metrics.citation_accuracy * 100).toFixed(1)}%</td>
                  <td>{(r.metrics.refusal_accuracy * 100).toFixed(1)}%</td>
                  <td>{r.metrics.p50_latency_ms.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
