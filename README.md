# RAG PDF Reader — React + FastAPI

Same pipeline as the hackathon sample (pdfminer → chunk → embed → Chroma →
RetrievalQA against `genailab.tcs.in`), split into a proper API + frontend
instead of Streamlit.

```
rag-app/
├── backend/     FastAPI app wrapping the RAG pipeline
└── frontend/    Vite + React UI ("Stacks")
```

## 1. Backend

```bash
cd backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env:
#   TCS_GENAI_API_KEY=<your team api key>
#   LLM_MODEL / EMBEDDING_MODEL — set to whatever your team was assigned

# corporate proxy note: this mirrors NODE_TLS_REJECT_UNAUTHORIZED=0 from the
# setup doc via VERIFY_SSL=false in .env — keep it false on the TCS network,
# flip to true if you deploy somewhere with a normal cert chain.

uvicorn main:app --reload --port 8000
```

Check it's actually talking to the model:
```bash
curl http://localhost:8000/api/health
```

## 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Opens on `http://localhost:5173`. The dev server proxies `/api/*` to
`http://localhost:8000` (see `vite.config.js`), so both just need to be
running side by side — no CORS fiddling needed locally.

## 3. Using it

1. Drop a PDF on the dropzone (left panel) — it gets extracted, chunked
   (1000 chars, 200 overlap, same as the sample), embedded, and indexed
   into a per-document Chroma store under `backend/chroma_store/`.
2. Click **Summarize** for the same summary prompt as the original script.
3. Use the ask box to run RetrievalQA questions against just that document.
   Each answer shows the source passages it was grounded in.
4. Multiple PDFs can be indexed at once — switch between them in the
   catalog list on the left.

## API surface (if you want to hit it directly, e.g. from Postman for a demo)

| Method | Path                          | Purpose                     |
|--------|-------------------------------|------------------------------|
| GET    | `/api/health`                 | Verify LLM connectivity      |
| POST   | `/api/documents`               | Upload + index a PDF (multipart `file`) |
| GET    | `/api/documents`               | List indexed docs            |
| POST   | `/api/documents/{id}/summarize`| Run the summary prompt       |
| POST   | `/api/documents/{id}/query`    | `{"question": "..."}`        |
| DELETE | `/api/documents/{id}`          | Drop an index                |

## Notes for the TCS network / hackathon judging

- `VERIFY_SSL=false` + `httpx.Client(verify=...)` is the direct equivalent
  of the `NODE_TLS_REJECT_UNAUTHORIZED=0` step in the vibe-coding tool setup
  — needed for the corporate SSL proxy in front of `genailab.tcs.in`.
- Chroma persists to disk per `doc_id`, so re-uploading the same file across
  restarts is fine — the backend just makes a fresh index each time.
- Everything is in-memory for the doc registry (`DOCS` dict in `main.py`).
  Fine for a hackathon demo; swap for a real DB if this goes further.
