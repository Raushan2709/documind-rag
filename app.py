from pathlib import Path
import tempfile

import streamlit as st

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from src.rag_pipeline import RAGPipeline
except ModuleNotFoundError:
    from rag_pipeline import RAGPipeline

st.set_page_config(page_title="DocuMind RAG", page_icon="📄", layout="wide")
st.title("DocuMind RAG — AI Document Q&A Assistant")
st.caption("Upload PDF, Markdown, or text documents and ask grounded questions with inline citations.")

if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline()
    sample = Path("data/sample_handbook.txt")
    if sample.exists():
        st.session_state.pipeline.ingest_file(sample)

pipeline: RAGPipeline = st.session_state.pipeline

with st.sidebar:
    st.header("Knowledge Base")
    uploaded = st.file_uploader("Upload documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if uploaded and st.button("Index Uploaded Files", type="primary"):
        total_added = 0
        for file in uploaded:
            suffix = Path(file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file.read())
                tmp_path = Path(tmp.name)
            chunks_added = pipeline.ingest_file(tmp_path)
            tmp_path.unlink(missing_ok=True)
            total_added += chunks_added
        st.success(f"Indexed {total_added} chunks across {len(uploaded)} file(s).")

    st.metric("Indexed Documents", len(pipeline.documents))
    st.metric("Total Chunks", len(pipeline.chunks))
    top_k = st.slider("Top-K Chunks to Retrieve", min_value=1, max_value=6, value=3)

question = st.text_input("Ask a question about your documents:", placeholder="e.g., What is the SLA response time for critical incidents?")
if st.button("Ask DocuMind") and question.strip():
    res = pipeline.query(question.strip(), top_k=top_k)
    st.subheader("Grounded Answer")
    st.write(res.answer)
    st.caption(f"Provider: `{res.provider}` | Latency: `{res.latency_ms} ms`")

    with st.expander("Retrieved Evidence Chunks"):
        for item in res.retrieved_chunks:
            st.markdown(f"**{item['source']} — Chunk #{item['chunk_id']}** (similarity: `{item['score']}`)")
            st.write(item["text"])
            st.divider()
