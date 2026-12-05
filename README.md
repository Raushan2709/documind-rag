# DocuMind RAG — AI Document Q&A & Evaluation Assistant

**Live App:** [documind-rag-jh8xxfdtfi4dgglzpvaeim.streamlit.app](https://documind-rag-jh8xxfdtfi4dgglzpvaeim.streamlit.app/)

DocuMind RAG is an end-to-end **Retrieval-Augmented Generation (RAG)** application built with **Python, FastAPI, and Streamlit**. It ingests PDF, Markdown, and text documents, retrieves relevant context chunks using vector similarity, generates grounded answers with inline source citations, and includes an automated evaluation harness to measure retrieval and citation quality.

---

## Key Features
- **Multi-Document Ingestion:** Upload and index `.pdf`, `.txt`, and `.md` files with configurable overlapping text chunking (`CHUNK_SIZE`, `CHUNK_OVERLAP`).
- **Grounded Q&A with Citations:** Enforces strict context-grounded responses with inline `[Source: filename | Chunk #]` citations and explicit refusal on out-of-scope queries to prevent hallucinations.
- **Pluggable LLM Architecture:** Runs out-of-the-box in offline `local` retrieval mode (zero API key required for demos) and supports live **Gemini** or **OpenAI** LLM synthesis via environment variables.
- **REST API + Interactive UI:** Exposes `/health`, `/documents`, `/ingest`, and `/query` endpoints via **FastAPI** alongside an interactive **Streamlit** frontend with latency tracking and expandable evidence chunks.
- **Automated Evaluation & Tests:** Includes a benchmark suite (`evaluate.py`) and unit tests (`test_rag.py`) measuring retrieval hit-rate, citation compliance, faithfulness, and query latency.

---

## Architecture

```text
PDF / TXT / MD Upload
        │
        ▼
 Text Extraction & Overlapping Chunker
        │
        ▼
 TF-IDF / Vector Index & Top-K Retriever
        │
        ▼
 Grounded Prompt Builder (Inline Citations + Refusal Guardrail)
        │
        ├──► FastAPI REST API (/ingest, /query, /documents)
        └──► Streamlit Web UI (Live Demo + Evidence Inspector)

Run Locally
Bash
# 1. Clone the repository
git clone [https://github.com/Raushan2709/documind-rag.git](https://github.com/Raushan2709/documind-rag.git)
cd documind-rag

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment (defaults to offline local mode)
cp .env.example .env

# 4. Run unit tests & evaluation harness
python -m pytest -v
python -m evaluate

# 5. Launch the Streamlit UI
python -m streamlit run app.py
