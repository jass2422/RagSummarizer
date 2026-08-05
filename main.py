"""
RAG PDF Summarizer — FastAPI backend

Wraps the same pipeline as the TCS hackathon sample code
(extract -> chunk -> embed -> Chroma -> RetrievalQA) behind a REST API,
so a React frontend can drive it instead of Streamlit.

Endpoints:
  POST /api/documents          upload a PDF, index it, return a doc_id
  POST /api/documents/{id}/summarize   run the summarization prompt
  POST /api/documents/{id}/query       ask a question about the doc
  GET  /api/documents           list indexed docs (id, filename, chunk count)
  DELETE /api/documents/{id}    drop an index from memory + disk
  GET  /api/health              sanity check the LLM connection
"""

import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Dict

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pdfminer.high_level import extract_text

load_dotenv()

BASE_URL = os.environ.get("TCS_GENAI_BASE_URL", "https://genailab.tcs.in")
API_KEY = os.environ.get("TCS_GENAI_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "azure/genailab-maas-gpt-4o-mini")
EMBEDDING_MODEL = os.environ.get(
    "EMBEDDING_MODEL", "azure/genailab-maas-text-embedding-3-large"
)
VERIFY_SSL = os.environ.get("VERIFY_SSL", "false").lower() == "true"
CHROMA_ROOT = Path(os.environ.get("CHROMA_ROOT", "./chroma_store"))
FRONTEND_ORIGIN = os.environ.get("FRONTEND_ORIGIN", "http://localhost:5173")
SUMMARY_PROMPT = "Please summarize this document based on the key topics:"

# Retrieval + cost tuning — override in .env without touching code.
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "150"))
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", "4"))          # fewer, more relevant chunks = fewer tokens
MAX_ANSWER_TOKENS = int(os.environ.get("MAX_ANSWER_TOKENS", "500"))
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0"))  # 0 = deterministic, less hallucination-prone

CHROMA_ROOT.mkdir(parents=True, exist_ok=True)

# --- PII redaction -----------------------------------------------------
# Strip common personal-data patterns before text is ever chunked, embedded,
# or sent to the LLM, so it never leaves the extraction step. Regex-based
# redaction is a floor, not a certified DPDP-compliance control — treat it
# as a guardrail, and layer stronger checks if this handles real PII.
_PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b"), "[REDACTED_PHONE]"),  # Indian mobile
    (re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "[REDACTED_ID]"),        # Aadhaar-style 12-digit
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[REDACTED_PAN]"),          # PAN-style
    (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),        # card numbers
]


def redact_pii(text: str) -> str:
    for pattern, placeholder in _PII_PATTERNS:
        text = pattern.sub(placeholder, text)
    return text


# --- Grounded QA prompt --------------------------------------------------
# Forces answers to come only from retrieved passages, and to say so
# explicitly when the document doesn't contain the answer, instead of
# the model filling the gap from its own general knowledge.
GROUNDED_QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "You are answering questions using ONLY the document passages below. "
        "Do not use outside knowledge, and do not guess.\n\n"
        "If the passages do not contain enough information to answer, "
        "reply exactly: \"This information is not present in the document.\" "
        "Do not speculate beyond what is stated.\n\n"
        "Passages:\n{context}\n\n"
        "Question: {question}\n"
        "Answer, citing only what the passages support:"
    ),
)

http_client = httpx.Client(verify=VERIFY_SSL)


# The genailab.tcs.in LiteLLM proxy authenticates via a custom header
# (x-litellm-api-key) rather than the standard "Authorization: Bearer ..."
# header the OpenAI SDK sends by default. We send both so this works
# whether the proxy checks one, the other, or either.
LITELLM_AUTH_HEADERS = {"x-litellm-api-key": API_KEY}


def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        base_url=BASE_URL,
        model=LLM_MODEL,
        api_key=API_KEY,
        http_client=http_client,
        default_headers=LITELLM_AUTH_HEADERS,
        temperature=LLM_TEMPERATURE,
        max_tokens=MAX_ANSWER_TOKENS,
    )


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        base_url=BASE_URL,
        model=EMBEDDING_MODEL,
        api_key=API_KEY,
        http_client=http_client,
        default_headers=LITELLM_AUTH_HEADERS,
    )


app = FastAPI(title="RAG PDF Summarizer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_ORIGIN, "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory registry: doc_id -> {filename, chunk_count, vectordb}
DOCS: Dict[str, dict] = {}


class QueryRequest(BaseModel):
    question: str


class SummarizeResponse(BaseModel):
    doc_id: str
    summary: str
    sources: list


class QueryResponse(BaseModel):
    doc_id: str
    answer: str
    sources: list


def _extract_sources(result: dict) -> list:
    docs = result.get("source_documents", []) or []
    out = []
    for d in docs:
        snippet = d.page_content[:220].strip()
        out.append(snippet + ("…" if len(d.page_content) > 220 else ""))
    return out


@app.get("/api/health")
def health():
    try:
        llm = get_llm()
        resp = llm.invoke("Reply with the single word: ok")
        return {"status": "ok", "llm_reply": getattr(resp, "content", str(resp))}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM connection failed: {e}")


@app.get("/api/documents")
def list_documents():
    return [
        {"doc_id": doc_id, "filename": meta["filename"], "chunks": meta["chunks"]}
        for doc_id, meta in DOCS.items()
    ]


@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    doc_id = uuid.uuid4().hex[:12]

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        raw_text = extract_text(tmp_path)
        if not raw_text or not raw_text.strip():
            raise HTTPException(
                status_code=422, detail="Could not extract any text from this PDF."
            )

        # Redact personal data before anything is chunked, embedded, or
        # sent to the LLM — nothing downstream ever sees raw PII.
        clean_text = redact_pii(raw_text)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        chunks = splitter.split_text(clean_text)

        persist_dir = str(CHROMA_ROOT / doc_id)
        vectordb = Chroma.from_texts(
            chunks, get_embeddings(), persist_directory=persist_dir
        )
        vectordb.persist()

        DOCS[doc_id] = {
            "filename": file.filename,
            "chunks": len(chunks),
            "persist_dir": persist_dir,
        }

        return {
            "doc_id": doc_id,
            "filename": file.filename,
            "chunks": len(chunks),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}")
    finally:
        os.unlink(tmp_path)


def _load_qa_chain(doc_id: str) -> RetrievalQA:
    meta = DOCS.get(doc_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Unknown doc_id. Upload it first.")

    vectordb = Chroma(
        persist_directory=meta["persist_dir"], embedding_function=get_embeddings()
    )
    # MMR (max marginal relevance) trades a bit of raw similarity for less
    # redundant chunks — pulling 5 near-duplicate passages doesn't help
    # accuracy and burns tokens; MMR spreads retrieval across the document.
    retriever = vectordb.as_retriever(
        search_type="mmr",
        search_kwargs={"k": RAG_TOP_K, "fetch_k": RAG_TOP_K * 3},
    )
    return RetrievalQA.from_chain_type(
        llm=get_llm(),
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": GROUNDED_QA_PROMPT},
    )


@app.post("/api/documents/{doc_id}/summarize", response_model=SummarizeResponse)
def summarize_document(doc_id: str):
    chain = _load_qa_chain(doc_id)
    try:
        result = chain.invoke(SUMMARY_PROMPT)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Summarization failed: {e}")

    return SummarizeResponse(
        doc_id=doc_id,
        summary=result.get("result", str(result)),
        sources=_extract_sources(result),
    )


@app.post("/api/documents/{doc_id}/query", response_model=QueryResponse)
def query_document(doc_id: str, body: QueryRequest):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    chain = _load_qa_chain(doc_id)
    try:
        result = chain.invoke(body.question)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Query failed: {e}")

    return QueryResponse(
        doc_id=doc_id,
        answer=result.get("result", str(result)),
        sources=_extract_sources(result),
    )


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    meta = DOCS.pop(doc_id, None)
    if not meta:
        raise HTTPException(status_code=404, detail="Unknown doc_id.")
    shutil.rmtree(meta["persist_dir"], ignore_errors=True)
    return {"status": "deleted", "doc_id": doc_id}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)