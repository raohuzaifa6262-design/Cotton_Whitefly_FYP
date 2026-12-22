"""Evaluate restored RAG retrieval and diagnose the previous 15-question run.

This script:
1. Audits ``rag/documents/cotton_rag_evaluation_results.csv`` (15 questions).
2. Runs live local retrieval (``top_k=5``) against ``rag/vector_db_restored/``
   using existing embeddings (no recomputation, no OpenRouter API calls).
3. Computes ``Precision@5``, ``Recall@5``, and ``MRR@5`` ONLY for questions
   that have human-annotated ``relevant_sources`` in
   ``evaluation/rag/ground_truth_annotations.csv`` (never inventing labels).
4. Saves detailed diagnostics and metrics to CSV and JSON.
"""

from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings  # noqa: E402
from backend.app.services.rag_service import RAGService  # noqa: E402

EVAL_DIR = PROJECT_ROOT / "evaluation" / "rag"
HIST_CSV = PROJECT_ROOT / "rag" / "documents" / "cotton_rag_evaluation_results.csv"
CHUNKS_JSONL = PROJECT_ROOT / "rag" / "documents" / "cotton_whitefly_chunks.jsonl"
GT_CSV = EVAL_DIR / "ground_truth_annotations.csv"


def ensure_ground_truth_template(questions: list[str]) -> pd.DataFrame:
    """Create blank ground-truth annotation CSV if not yet present."""
    if GT_CSV.exists():
        return pd.read_csv(GT_CSV, keep_default_na=False)

    df = pd.DataFrame(
        {
            "question": questions,
            "relevant_sources": ["" for _ in questions],
            "reference_answer": ["" for _ in questions],
            "annotation_notes": [
                "Fill relevant_sources as semicolon-separated PDF filenames (e.g. 'SLW booklet - May 2018.pdf; pnwhiteflies.pdf')"
                for _ in questions
            ],
        }
    )
    df.to_csv(GT_CSV, index=False, encoding="utf-8")
    return df


def parse_relevant_sources(raw: str) -> set[str]:
    if not raw or not str(raw).strip():
        return set()
    return {item.strip() for item in str(raw).split(";") if item.strip()}


def diagnose_historical_row(row: pd.Series) -> str:
    """Categorize the failure or limitation observed in the historical 15-question CSV."""
    status = str(row.get("status", "")).strip()
    answer = str(row.get("answer", "")).strip()
    if status == "Failed" or not answer or answer.lower() == "nan":
        return (
            "LLM returned empty/None answer (openrouter/free routed to reasoning model "
            "exceeding max_tokens=500 or hit 429 free-models-per-day limit); retrieval succeeded."
        )
    if "does not contain information" in answer.lower():
        return (
            "Marked 'Success' by non-empty check, but LLM reported retrieved top-5 context "
            "lacked answer (e.g., humidity specifics absent in top-5 chunks)."
        )
    return "Generated grounded answer from retrieved context."


def check_corpus_keyword_coverage() -> dict[str, int]:
    """Count exact chunk mentions for diagnostic topics (e.g., humidity, Multan)."""
    counts = {"humidity": 0, "relative humidity": 0, "multan": 0, "temperature": 0}
    if not CHUNKS_JSONL.exists():
        return counts
    with CHUNKS_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            txt = json.loads(line).get("text", "").lower()
            for kw in counts:
                if kw in txt:
                    counts[kw] += 1
    return counts


def main() -> int:
    if not HIST_CSV.exists():
        raise FileNotFoundError(f"Historical RAG evaluation CSV not found: {HIST_CSV}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    hist_df = pd.read_csv(HIST_CSV, keep_default_na=False)
    questions = hist_df["question"].tolist()
    gt_df = ensure_ground_truth_template(questions)
    gt_map = {row["question"]: row for _, row in gt_df.iterrows()}

    cfg = get_settings()
    rag = RAGService(cfg.CHROMA_DB_PATH, cfg.CHROMA_COLLECTION_NAME, cfg.EMBEDDING_MODEL_NAME)
    rag.load()

    records = []
    annotated_precisions: list[float] = []
    annotated_recalls: list[float] = []
    annotated_mrrs: list[float] = []

    for idx, row in hist_df.iterrows():
        q = row["question"]
        hist_sources_raw = row.get("retrieved_sources", "[]")
        try:
            hist_sources = ast.literal_eval(hist_sources_raw) if hist_sources_raw else []
        except Exception:
            hist_sources = []

        chunks, retrieval_ms = rag.retrieve(q, top_k=5)
        current_sources = [f"{c['filename']} - Page {c['page']}" for c in chunks]
        current_filenames = [c["filename"] for c in chunks]
        distances = [c["distance"] for c in chunks]
        similarities = [c["similarity"] for c in chunks]

        gt_row = gt_map.get(q, {})
        relevant = parse_relevant_sources(gt_row.get("relevant_sources", ""))

        if relevant:
            hits = [fn in relevant for fn in current_filenames]
            p_at_5 = sum(hits) / len(hits)
            r_at_5 = len(set(current_filenames) & relevant) / len(relevant)
            mrr = 0.0
            for rank, hit in enumerate(hits, start=1):
                if hit:
                    mrr = 1.0 / rank
                    break
            annotated_precisions.append(p_at_5)
            annotated_recalls.append(r_at_5)
            annotated_mrrs.append(mrr)
        else:
            p_at_5 = None
            r_at_5 = None
            mrr = None

        records.append(
            {
                "question_id": idx + 1,
                "question": q,
                "historical_status": row["status"],
                "historical_diagnosis": diagnose_historical_row(row),
                "historical_sources_match_restored": hist_sources == current_sources,
                "retrieval_time_ms": retrieval_ms,
                "top_1_source": current_sources[0] if current_sources else "",
                "top_1_cosine_distance": distances[0] if distances else None,
                "mean_cosine_distance": round(sum(distances) / len(distances), 4) if distances else None,
                "mean_similarity": round(sum(similarities) / len(similarities), 4) if similarities else None,
                "retrieved_sources_top5": "; ".join(current_sources),
                "has_ground_truth_labels": bool(relevant),
                "precision_at_5": round(p_at_5, 4) if p_at_5 is not None else None,
                "recall_at_5": round(r_at_5, 4) if r_at_5 is not None else None,
                "mrr_at_5": round(mrr, 4) if mrr is not None else None,
            }
        )

    out_df = pd.DataFrame(records)
    csv_out = EVAL_DIR / "rag_retrieval_evaluation.csv"
    out_df.to_csv(csv_out, index=False, encoding="utf-8")

    latencies = [r["retrieval_time_ms"] for r in records]
    mean_dists = [r["mean_cosine_distance"] for r in records if r["mean_cosine_distance"] is not None]
    corpus_keywords = check_corpus_keyword_coverage()

    summary = {
        "collection_name": cfg.CHROMA_COLLECTION_NAME,
        "collection_count": rag.document_count,
        "embedding_model": cfg.EMBEDDING_MODEL_NAME,
        "total_questions": len(records),
        "historical_run_breakdown": {
            "reported_success": int((hist_df["status"] == "Success").sum()),
            "reported_failed": int((hist_df["status"] == "Failed").sum()),
            "all_15_had_retrieved_sources": bool(all(hist_df["retrieved_sources"].str.len() > 2)),
            "false_success_count": int(
                hist_df["answer"].str.contains("does not contain information", case=False, na=False).sum()
            ),
        },
        "restoration_exact_source_order_matches": int(
            sum(1 for r in records if r["historical_sources_match_restored"])
        ),
        "retrieval_latency_ms": {
            "min": round(min(latencies), 2),
            "mean": round(sum(latencies) / len(latencies), 2),
            "max": round(max(latencies), 2),
        },
        "mean_top5_cosine_distance_across_queries": round(sum(mean_dists) / len(mean_dists), 4),
        "corpus_keyword_chunk_counts": corpus_keywords,
        "ground_truth_ir_metrics": {
            "annotated_questions": len(annotated_precisions),
            "unannotated_questions": len(records) - len(annotated_precisions),
            "precision_at_5": (
                round(sum(annotated_precisions) / len(annotated_precisions), 4)
                if annotated_precisions
                else None
            ),
            "recall_at_5": (
                round(sum(annotated_recalls) / len(annotated_recalls), 4)
                if annotated_recalls
                else None
            ),
            "mrr_at_5": (
                round(sum(annotated_mrrs) / len(annotated_mrrs), 4)
                if annotated_mrrs
                else None
            ),
            "manual_annotation_required": len(annotated_precisions) < len(records),
            "ground_truth_file": str(GT_CSV),
        },
        "live_llm_generation_metrics_tested": False,
        "live_llm_note": (
            "Faithfulness, Answer Correctness, and Citation Accuracy require live LLM generation "
            "and human-authored reference answers."
        ),
    }

    json_out = EVAL_DIR / "rag_evaluation_summary.json"
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("RAG evaluation saved:")
    print(f"  - {csv_out}")
    print(f"  - {json_out}")
    print(f"  - Ground-truth template: {GT_CSV}")
    print("Exact historical retrieval order matches:", f"{summary['restoration_exact_source_order_matches']}/{len(records)}")
    print("Retrieval latency (ms):", summary["retrieval_latency_ms"])
    print("Annotated IR questions:", f"{len(annotated_precisions)}/{len(records)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
