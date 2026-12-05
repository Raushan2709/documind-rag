# DocuMind RAG — AI Document Q&A & Evaluation Assistant

[[https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white]](https://documind-rag-jh8xxfdtfi4dgglzpvaeim.streamlit.app/)
[[https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white]](https://www.python.org/)
[[https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white]](https://fastapi.tiangolo.com/)
[[https://img.shields.io/badge/RAG-LangChain%20%7C%20FAISS-1C3C3C?style=for-the-badge]](https://www.langchain.com/)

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
