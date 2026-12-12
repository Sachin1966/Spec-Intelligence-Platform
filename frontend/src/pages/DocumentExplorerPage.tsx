import { useEffect, useState } from "react";
import { api } from "../services/api";
import type { DocumentPageResponse, DocumentRecord } from "../types/api";

export function DocumentExplorerPage() {
  const [docs, setDocs] = useState<DocumentRecord[]>([]);
  const [selectedDoc, setSelectedDoc] = useState<DocumentRecord | null>(null);
  const [page, setPage] = useState(1);
  const [pageData, setPageData] = useState<DocumentPageResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.listDocuments().then((r) => {
      setDocs(r.documents);
      if (r.documents.length > 0) setSelectedDoc(r.documents[0]);
    }).catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    if (!selectedDoc) return;
    api.getDocumentPage(selectedDoc.doc_id, page)
      .then((d) => { setPageData(d); setError(null); })
      .catch((e) => setError(e.message));
  }, [selectedDoc, page]);

  return (
    <div className="split-grid">
      <div className="card">
        <div className="card-label">Documents ({docs.length})</div>
        <div className="stack-sm">
          {docs.length === 0 && <p className="muted-sm">No documents uploaded yet. Go to Ingestion to upload PDFs.</p>}
          {docs.map((d) => (
            <button
              key={d.doc_id}
              className={`list-item ${selectedDoc?.doc_id === d.doc_id ? "active" : ""}`}
              onClick={() => { setSelectedDoc(d); setPage(1); }}
            >
              <div><strong>{d.doc_id}</strong></div>
              <div className="muted-sm">{d.document_revision} · {d.page_count} pages · {d.ingestion_status}</div>
            </button>
          ))}
        </div>
      </div>

      <div className="card">
        {selectedDoc ? (
          <>
            <div className="card-header">
              <div>
                <div className="card-label">{selectedDoc.title} ({selectedDoc.document_revision})</div>
              </div>
              <div className="btn-group">
                <button className="btn" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>Prev</button>
                <span className="mono">Page {page} / {selectedDoc.page_count}</span>
                <button className="btn" disabled={page >= selectedDoc.page_count} onClick={() => setPage((p) => p + 1)}>Next</button>
              </div>
            </div>
            {error && <p className="err-text">{error}</p>}
            {pageData && (
              <div className="stack-sm">
                {pageData.image_path && (
                  <img
                    className="page-preview"
                    src={`/api/documents/${encodeURIComponent(selectedDoc.doc_id)}/pages/${page}/image`}
                    alt={`${selectedDoc.doc_id} page ${page}`}
                  />
                )}
                <div className="card-label">Extracted Elements ({pageData.elements.length})</div>
                {pageData.elements.map((el) => (
                  <div key={el.element_id} className="subcard">
                    <div className="muted-sm">
                      <strong>{el.element_type}</strong> {el.section_number ? `· §${el.section_number}` : ""} · {el.extraction_method}
                    </div>
                    <pre className="pre-text">{el.text}</pre>
                  </div>
                ))}
              </div>
            )}
          </>
        ) : (
          <p className="muted-sm">Select a document to inspect its pages and extracted elements.</p>
        )}
      </div>
    </div>
  );
}
