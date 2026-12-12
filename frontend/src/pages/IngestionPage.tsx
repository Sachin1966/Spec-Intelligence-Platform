import { useEffect, useState } from "react";
import { api } from "../services/api";
import type { DocumentRecord, IngestionJobRecord } from "../types/api";

interface Props {
  onRefreshHealth: () => void;
}

export function IngestionPage({ onRefreshHealth }: Props) {
  const [docs, setDocs] = useState<DocumentRecord[]>([]);
  const [job, setJob] = useState<IngestionJobRecord | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  function loadDocs() {
    api.listDocuments().then((r) => setDocs(r.documents)).catch((e) => setError(e.message));
  }

  useEffect(() => {
    loadDocs();
  }, []);

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    if (!e.target.files || e.target.files.length === 0) return;
    setError(null);
    setMessage("Uploading...");
    try {
      const uploaded = await api.uploadDocuments(e.target.files);
      setMessage(`Registered ${uploaded.length} document(s).`);
      loadDocs();
      onRefreshHealth();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setMessage(null);
    }
  }

  async function handleStartIngestion(docIds?: string[]) {
    setError(null);
    try {
      const started = await api.startIngestion(docIds);
      setJob(started);
      const timer = setInterval(async () => {
        try {
          const st = await api.getIngestionStatus(started.job_id);
          setJob(st);
          if (st.status === "completed" || st.status === "failed") {
            clearInterval(timer);
            loadDocs();
            onRefreshHealth();
          }
        } catch {
          clearInterval(timer);
        }
      }, 1500);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  return (
    <div className="stack">
      <div className="card card-header">
        <div>
          <div className="card-label">Upload Specification PDFs / ZIPs</div>
          <p className="muted-sm">SHA-256 deduplication is enforced automatically.</p>
        </div>
        <div className="btn-group">
          <input type="file" accept=".pdf,.zip" multiple onChange={handleUpload} />
          <button className="btn primary" disabled={docs.length === 0} onClick={() => handleStartIngestion()}>
            Ingest All Pending
          </button>
        </div>
      </div>

      {message && <div className="card">{message}</div>}
      {error && <div className="card alert-err">{error}</div>}

      {job && (
        <div className="card">
          <div className="card-label">Job {job.job_id} — {job.status.toUpperCase()}</div>
          <div className="meta-row">
            <span>Pages: {job.processed_pages} / {job.total_pages}</span>
            <span>Elements: {job.elements_extracted}</span>
            <span>Tables: {job.tables_extracted}</span>
            <span>Figures: {job.figures_extracted}</span>
            {job.duration_seconds != null && <span>Duration: {job.duration_seconds}s</span>}
          </div>
          {job.errors.length > 0 && <pre className="err-text">{job.errors.join("\n")}</pre>}
        </div>
      )}

      <div className="card">
        <div className="card-label">Registered Corpus ({docs.length})</div>
        <table className="table">
          <thead>
            <tr>
              <th>Doc ID</th>
              <th>Revision</th>
              <th>Pages</th>
              <th>Elements</th>
              <th>Tables</th>
              <th>Figures</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {docs.map((d) => (
              <tr key={d.doc_id}>
                <td><strong>{d.doc_id}</strong></td>
                <td>{d.document_revision}</td>
                <td>{d.page_count}</td>
                <td>{d.element_count}</td>
                <td>{d.table_count}</td>
                <td>{d.figure_count}</td>
                <td><span className="pill">{d.ingestion_status}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
