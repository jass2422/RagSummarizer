import React, { useCallback, useEffect, useRef, useState } from "react";

const API = "/api";

function callNumber(docId) {
  // stylize the doc_id as a library "call number"
  return docId.match(/.{1,4}/g).join("-").toUpperCase();
}

async function api(path, options = {}) {
  const res = await fetch(`${API}${path}`, options);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json();
}

function Spinner({ label }) {
  return (
    <div className="spinner-row">
      <span className="spinner" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}

function SourceCard({ text, index }) {
  return (
    <div className="source-card">
      <span className="source-tab">CITATION {String(index + 1).padStart(2, "0")}</span>
      <p>{text}</p>
    </div>
  );
}

export default function App() {
  const [docs, setDocs] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState("");

  const [summary, setSummary] = useState(null);
  const [summarizing, setSummarizing] = useState(false);

  const [question, setQuestion] = useState("");
  const [thread, setThread] = useState([]); // {role, text, sources}
  const [asking, setAsking] = useState(false);

  const fileInputRef = useRef(null);

  const refreshDocs = useCallback(async () => {
    try {
      const list = await api("/documents");
      setDocs(list);
    } catch (e) {
      setError(e.message);
    }
  }, []);

  useEffect(() => {
    refreshDocs();
  }, [refreshDocs]);

  useEffect(() => {
    setSummary(null);
    setThread([]);
  }, [activeId]);

  const active = docs.find((d) => d.doc_id === activeId);

  const handleFiles = async (fileList) => {
    const file = fileList?.[0];
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Only PDF files are supported.");
      return;
    }
    setError("");
    setUploading(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const result = await api("/documents", { method: "POST", body: form });
      await refreshDocs();
      setActiveId(result.doc_id);
    } catch (e) {
      setError(e.message);
    } finally {
      setUploading(false);
    }
  };

  const runSummarize = async () => {
    if (!activeId) return;
    setSummarizing(true);
    setError("");
    try {
      const result = await api(`/documents/${activeId}/summarize`, { method: "POST" });
      setSummary(result);
    } catch (e) {
      setError(e.message);
    } finally {
      setSummarizing(false);
    }
  };

  const askQuestion = async (e) => {
    e.preventDefault();
    if (!activeId || !question.trim()) return;
    const q = question.trim();
    setThread((t) => [...t, { role: "user", text: q }]);
    setQuestion("");
    setAsking(true);
    setError("");
    try {
      const result = await api(`/documents/${activeId}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
      });
      setThread((t) => [
        ...t,
        { role: "assistant", text: result.answer, sources: result.sources },
      ]);
    } catch (e) {
      setThread((t) => [
        ...t,
        { role: "error", text: e.message },
      ]);
    } finally {
      setAsking(false);
    }
  };

  const removeDoc = async (docId) => {
    try {
      await api(`/documents/${docId}`, { method: "DELETE" });
      if (activeId === docId) setActiveId(null);
      await refreshDocs();
    } catch (e) {
      setError(e.message);
    }
  };

  return (
    <div className="app">
      <header className="masthead">
        <div className="masthead-mark">§</div>
        <div>
          <h1>Stacks</h1>
          <p className="masthead-sub">A reading room for your documents — ask, don't just search.</p>
        </div>
      </header>

      <div className="layout">
        {/* Left: the shelf */}
        <aside className="shelf">
          <div
            className={`dropzone ${dragOver ? "dropzone-active" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              handleFiles(e.dataTransfer.files);
            }}
            onClick={() => fileInputRef.current?.click()}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="application/pdf"
              hidden
              onChange={(e) => handleFiles(e.target.files)}
            />
            {uploading ? (
              <Spinner label="Indexing document…" />
            ) : (
              <>
                <span className="dropzone-icon">＋</span>
                <span>Drop a PDF, or click to browse</span>
              </>
            )}
          </div>

          <h2 className="shelf-heading">Catalog</h2>
          {docs.length === 0 && <p className="shelf-empty">Nothing shelved yet.</p>}
          <ul className="shelf-list">
            {docs.map((d) => (
              <li
                key={d.doc_id}
                className={`shelf-item ${d.doc_id === activeId ? "shelf-item-active" : ""}`}
                onClick={() => setActiveId(d.doc_id)}
              >
                <div className="shelf-item-title">{d.filename}</div>
                <div className="shelf-item-meta">
                  <span className="call-number">{callNumber(d.doc_id)}</span>
                  <span>{d.chunks} passages</span>
                </div>
                <button
                  className="shelf-item-remove"
                  onClick={(e) => {
                    e.stopPropagation();
                    removeDoc(d.doc_id);
                  }}
                  aria-label={`Remove ${d.filename}`}
                >
                  ×
                </button>
              </li>
            ))}
          </ul>
        </aside>

        {/* Right: reading room */}
        <main className="reading-room">
          {error && <div className="error-banner">{error}</div>}

          {!active && (
            <div className="empty-state">
              <p>Pick a document from the catalog, or shelve a new one, to begin.</p>
            </div>
          )}

          {active && (
            <>
              <div className="doc-banner">
                <div>
                  <span className="eyebrow">Now reading</span>
                  <h2>{active.filename}</h2>
                </div>
                <button
                  className="btn-primary"
                  onClick={runSummarize}
                  disabled={summarizing}
                >
                  {summarizing ? "Summarizing…" : "Summarize"}
                </button>
              </div>

              {summarizing && <Spinner label="Reading through the passages…" />}

              {summary && (
                <section className="summary-block">
                  <span className="eyebrow">Summary</span>
                  <p className="summary-text">{summary.summary}</p>
                  {summary.sources?.length > 0 && (
                    <div className="sources-grid">
                      {summary.sources.map((s, i) => (
                        <SourceCard key={i} text={s} index={i} />
                      ))}
                    </div>
                  )}
                </section>
              )}

              <section className="chat">
                <span className="eyebrow">Ask the document</span>
                <div className="thread">
                  {thread.length === 0 && (
                    <p className="thread-empty">
                      Questions you ask are answered only from this document's passages.
                    </p>
                  )}
                  {thread.map((m, i) => (
                    <div key={i} className={`bubble bubble-${m.role}`}>
                      <p>{m.text}</p>
                      {m.sources?.length > 0 && (
                        <div className="sources-grid sources-grid-compact">
                          {m.sources.map((s, j) => (
                            <SourceCard key={j} text={s} index={j} />
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                  {asking && <Spinner label="Searching passages…" />}
                </div>

                <form className="ask-form" onSubmit={askQuestion}>
                  <input
                    type="text"
                    placeholder="What does this document say about…"
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    disabled={asking}
                  />
                  <button type="submit" className="btn-primary" disabled={asking || !question.trim()}>
                    Ask
                  </button>
                </form>
              </section>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
