from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.rag_pipeline import RAGPipeline

app = FastAPI(
    title="DocuMind RAG API",
    description="REST API for document ingestion, semantic retrieval, and grounded Q&A.",
    version="1.0.0",
)

pipeline = RAGPipeline()

# Auto-load sample handbook on startup if present
sample_path = Path("data/sample_handbook.txt")
if sample_path.exists():
    pipeline.ingest_file(sample_path)


class IngestRequest(BaseModel):
    source: str = Field(..., min_length=1, description="Logical document name")
    text: str = Field(..., min_length=10, description="Raw document text to index")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Natural language question")
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "provider": pipeline.provider,
        "indexed_documents": len(pipeline.documents),
        "indexed_chunks": len(pipeline.chunks),
    }


@app.get("/documents")
def list_documents() -> dict:
    return {"documents": pipeline.documents, "total_chunks": len(pipeline.chunks)}


@app.post("/ingest")
def ingest_document(payload: IngestRequest) -> dict:
    added = pipeline.ingest_text(payload.text, source=payload.source)
    return {
        "source": payload.source,
        "chunks_added": added,
        "total_chunks": len(pipeline.chunks),
    }


@app.post("/query")
def query_documents(payload: QueryRequest) -> dict:
    if not pipeline.chunks:
        raise HTTPException(status_code=400, detail="No documents indexed yet.")
    response = pipeline.query(payload.question, top_k=payload.top_k)
    return {
        "answer": response.answer,
        "citations": response.citations,
        "retrieved_chunks": response.retrieved_chunks,
        "provider": response.provider,
        "latency_ms": response.latency_ms,
    }
