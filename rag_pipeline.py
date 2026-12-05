from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from src.config import settings
except ModuleNotFoundError:
    from config import settings

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "what", "when", "where", "who", "how", "does",
    "do", "can", "i", "we", "you", "they", "this", "these", "those", "or",
}


@dataclass
class DocumentChunk:
    chunk_id: int
    source: str
    text: str
    tokens: Dict[str, float] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    chunk: DocumentChunk
    score: float


@dataclass
class RAGResponse:
    answer: str
    citations: List[str]
    retrieved_chunks: List[Dict[str, object]]
    prompt_used: str
    provider: str
    latency_ms: float


def tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [w for w in words if len(w) > 1 and w not in STOPWORDS]


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> List[str]:
    """Split text into overlapping character chunks respecting sentence boundaries."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            # Prefer splitting on a sentence or word boundary
            boundary = max(cleaned.rfind(". ", start, end), cleaned.rfind(" ", start, end))
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def extract_text_from_file(file_path: Path) -> str:
    """Read plain text, markdown, or PDF files."""
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    raise ValueError(f"Unsupported file type: {suffix}")


def build_grounded_prompt(query: str, results: List[RetrievalResult]) -> str:
    """Construct a structured RAG prompt that enforces grounded citations."""
    context_blocks = []
    for res in results:
        tag = f"[Source: {res.chunk.source} | Chunk #{res.chunk.chunk_id}]"
        context_blocks.append(f"{tag}\n{res.chunk.text}")
    context_str = "\n\n".join(context_blocks)
    return (
        "You are DocuMind, a precise technical assistant. Answer the user's question "
        "using ONLY the provided context snippets. Cite every factual claim inline using "
        "the exact tag [Source: <file> | Chunk #<id>]. If the context does not contain "
        "the answer, state clearly that the uploaded documents do not cover it.\n\n"
        f"CONTEXT:\n{context_str}\n\n"
        f"QUESTION: {query}\n\n"
        "GROUNDED ANSWER:"
    )


class RAGPipeline:
    """Modular RAG engine with TF-IDF vector retrieval and pluggable LLM backends."""

    def __init__(
        self,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
        provider: str = settings.llm_provider,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.provider = provider
        self.chunks: List[DocumentChunk] = []
        self.idf: Dict[str, float] = {}
        self.documents: List[str] = []

    def ingest_text(self, text: str, source: str) -> int:
        raw_chunks = chunk_text(text, self.chunk_size, self.chunk_overlap)
        start_id = len(self.chunks) + 1
        for offset, piece in enumerate(raw_chunks):
            self.chunks.append(
                DocumentChunk(chunk_id=start_id + offset, source=source, text=piece)
            )
        if source not in self.documents:
            self.documents.append(source)
        self._rebuild_index()
        return len(raw_chunks)

    def ingest_file(self, file_path: Path) -> int:
        text = extract_text_from_file(file_path)
        return self.ingest_text(text, source=file_path.name)

    def _rebuild_index(self) -> None:
        doc_freq: Counter[str] = Counter()
        tokenized_chunks: List[List[str]] = []
        for chunk in self.chunks:
            toks = tokenize(chunk.text)
            tokenized_chunks.append(toks)
            for term in set(toks):
                doc_freq[term] += 1

        total = max(1, len(self.chunks))
        self.idf = {
            term: math.log((total + 1) / (df + 1)) + 1.0
            for term, df in doc_freq.items()
        }

        for chunk, toks in zip(self.chunks, tokenized_chunks):
            tf = Counter(toks)
            vec = {term: (count / max(1, len(toks))) * self.idf.get(term, 1.0) for term, count in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            chunk.tokens = {term: val / norm for term, val in vec.items()}

    def retrieve(self, query: str, top_k: int = settings.top_k) -> List[RetrievalResult]:
        if not self.chunks:
            return []
        q_toks = tokenize(query)
        if not q_toks:
            return []
        tf = Counter(q_toks)
        q_vec = {term: (count / len(q_toks)) * self.idf.get(term, 1.0) for term, count in tf.items()}
        norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {term: val / norm for term, val in q_vec.items()}

        scored: List[RetrievalResult] = []
        for chunk in self.chunks:
            score = sum(q_vec[t] * chunk.tokens.get(t, 0.0) for t in q_vec)
            if score > 0:
                scored.append(RetrievalResult(chunk=chunk, score=round(score, 4)))

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def _generate_local_answer(self, query: str, results: List[RetrievalResult]) -> str:
        if not results or results[0].score < 0.08:
            return "The uploaded documents do not contain enough information to answer this question."
        q_terms = set(tokenize(query))
        selected_lines: List[str] = []
        for res in results[:2]:
            sentences = re.split(r"(?<=[.!?])\s+", res.chunk.text)
            ranked = sorted(
                sentences,
                key=lambda s: len(q_terms.intersection(set(tokenize(s)))),
                reverse=True,
            )
            best_sentence = ranked[0].strip() if ranked else res.chunk.text[:220]
            tag = f"[Source: {res.chunk.source} | Chunk #{res.chunk.chunk_id}]"
            selected_lines.append(f"{best_sentence} {tag}")
        return " ".join(selected_lines)

    def _generate_with_llm(self, prompt: str, query: str, results: List[RetrievalResult]) -> str:
        if self.provider == "gemini" and settings.gemini_api_key:
            import requests
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={settings.gemini_api_key}"
            )
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()

        if self.provider == "openai" and settings.openai_api_key:
            import requests
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                },
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()

        return self._generate_local_answer(query, results)

    def query(self, question: str, top_k: int = settings.top_k) -> RAGResponse:
        t0 = time.perf_counter()
        results = self.retrieve(question, top_k=top_k)
        prompt = build_grounded_prompt(question, results)
        answer = self._generate_with_llm(prompt, question, results)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        citations = [
            f"{r.chunk.source} (Chunk #{r.chunk.chunk_id}, score={r.score})"
            for r in results
        ]
        retrieved_payload = [
            {
                "chunk_id": r.chunk.chunk_id,
                "source": r.chunk.source,
                "score": r.score,
                "text": r.chunk.text,
            }
            for r in results
        ]
        return RAGResponse(
            answer=answer,
            citations=citations,
            retrieved_chunks=retrieved_payload,
            prompt_used=prompt,
            provider=self.provider,
            latency_ms=latency_ms,
        )
