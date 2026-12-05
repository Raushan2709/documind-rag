import json
from pathlib import Path
from typing import List, Dict, Any

from src.rag_pipeline import RAGPipeline


def run_evaluation(
    docs_path: Path = Path("data/sample_handbook.txt"),
    eval_path: Path = Path("data/eval_questions.json"),
) -> Dict[str, Any]:
    pipeline = RAGPipeline(provider="local")
    pipeline.ingest_file(docs_path)
    cases = json.loads(eval_path.read_text(encoding="utf-8"))

    results: List[Dict[str, Any]] = []
    hits = 0
    citation_ok = 0
    keyword_scores: List[float] = []
    latencies: List[float] = []

    for case in cases:
        res = pipeline.query(case["question"], top_k=3)
        latencies.append(res.latency_ms)

        retrieved_text = " ".join(c["text"].lower() for c in res.retrieved_chunks)
        expected_kws = [kw.lower() for kw in case["expected_keywords"]]

        if case.get("should_refuse", False):
            passed = "do not contain" in res.answer.lower()
            kw_score = 1.0 if passed else 0.0
            has_citation = True
        else:
            matched_retrieval = sum(1 for kw in expected_kws if kw in retrieved_text)
            passed = matched_retrieval >= max(1, len(expected_kws) // 2)
            matched_answer = sum(1 for kw in expected_kws if kw in res.answer.lower())
            kw_score = round(matched_answer / max(1, len(expected_kws)), 2)
            has_citation = "[Source:" in res.answer

        hits += int(passed)
        citation_ok += int(has_citation)
        keyword_scores.append(kw_score)
        results.append(
            {
                "id": case["id"],
                "question": case["question"],
                "retrieval_hit": passed,
                "citation_present": has_citation,
                "keyword_faithfulness": kw_score,
                "latency_ms": res.latency_ms,
                "answer": res.answer,
            }
        )

    summary = {
        "total_cases": len(cases),
        "retrieval_hit_rate": round(hits / max(1, len(cases)) * 100, 1),
        "citation_compliance_rate": round(citation_ok / max(1, len(cases)) * 100, 1),
        "avg_keyword_faithfulness": round(sum(keyword_scores) / max(1, len(keyword_scores)) * 100, 1),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "results": results,
    }
    return summary


def write_report(summary: Dict[str, Any], out_dir: Path = Path(".")) -> None:
    (out_dir / "eval_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# DocuMind RAG Evaluation Report",
        "",
        f"- **Total Test Cases:** {summary['total_cases']}",
        f"- **Retrieval Hit Rate:** {summary['retrieval_hit_rate']}%",
        f"- **Citation Compliance Rate:** {summary['citation_compliance_rate']}%",
        f"- **Average Keyword Faithfulness:** {summary['avg_keyword_faithfulness']}%",
        f"- **Average Query Latency:** {summary['avg_latency_ms']} ms",
        "",
        "| ID | Question | Hit | Citation | Faithfulness | Latency (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for row in summary["results"]:
        lines.append(
            f"| {row['id']} | {row['question']} | {'PASS' if row['retrieval_hit'] else 'FAIL'} | "
            f"{'YES' if row['citation_present'] else 'NO'} | {int(row['keyword_faithfulness']*100)}% | {row['latency_ms']} |"
        )
    (out_dir / "eval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    report = run_evaluation()
    write_report(report)
    print(
        f"Evaluation complete: Hit Rate={report['retrieval_hit_rate']}%, "
        f"Citation Compliance={report['citation_compliance_rate']}%, "
        f"Faithfulness={report['avg_keyword_faithfulness']}%, "
        f"Avg Latency={report['avg_latency_ms']} ms"
    )
