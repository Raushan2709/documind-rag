from pathlib import Path
import unittest

from src.rag_pipeline import RAGPipeline, chunk_text


class TestRAGPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = RAGPipeline(chunk_size=350, chunk_overlap=50, provider="local")
        sample = Path("data/sample_handbook.txt")
        self.pipeline.ingest_file(sample)

    def test_chunking_produces_non_empty_chunks(self) -> None:
        chunks = chunk_text("Hello world. " * 60, chunk_size=120, chunk_overlap=20)
        self.assertGreater(len(chunks), 2)

    def test_retrieval_and_citation_grounding(self) -> None:
        res = self.pipeline.query("What is the SLA for P1 outages?")
        self.assertIn("4 hours", res.answer)
        self.assertIn("[Source: sample_handbook.txt", res.answer)
        self.assertGreater(len(res.retrieved_chunks), 0)

    def test_out_of_scope_refusal(self) -> None:
        res = self.pipeline.query("What is the office cafeteria lunch menu for Fridays?")
        self.assertIn("do not contain", res.answer.lower())


if __name__ == "__main__":
    unittest.main()
