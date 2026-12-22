"""Evaluate end-to-end backend integration, latency, and failure handling.

Tests local FastAPI endpoints via TestClient without making paid OpenRouter
calls, explicitly separating real local execution (YOLO detection, ChromaDB
retrieval, error guards) from mocked LLM advisory generation.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.main import create_app  # noqa: E402

EVAL_DIR = PROJECT_ROOT / "evaluation" / "integration"
YOLO_ZIP = PROJECT_ROOT / "existing_work" / "YOLO" / "zip_backup" / "project_backup(YOLOv8n).zip"


def load_labeled_test_images(limit: int = 10) -> list[tuple[str, bytes]]:
    """Read up to ``limit`` labeled test images from the preserved YOLO backup ZIP."""
    samples: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(YOLO_ZIP, "r") as zf:
        names_set = set(zf.namelist())
        for name in sorted(names_set):
            if name.startswith("whitefly_dataset/test/labels/") and name.endswith(".txt"):
                if zf.read(name).decode("utf-8", errors="replace").strip():
                    img_name = (
                        name.replace("whitefly_dataset/test/labels/", "whitefly_dataset/test/images/")
                        .rsplit(".", 1)[0]
                        + ".jpg"
                    )
                    if img_name in names_set:
                        samples.append((img_name.split("/")[-1], zf.read(img_name)))
                        if len(samples) >= limit:
                            break
    return samples


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def main() -> int:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    samples = load_labeled_test_images(limit=10)
    if not samples:
        raise FileNotFoundError("No labeled sample images found in YOLO backup ZIP.")

    app = create_app(
        settings=Settings(_env_file=None, GEMINI_API_KEY="", OPENROUTER_API_KEY=""),
        load_models=True,
    )
    rows: list[dict] = []

    with TestClient(app) as client:
        # 1. Health check
        h_resp = client.get("/health")
        rows.append(
            {
                "test_type": "local_real",
                "case_name": "health_check",
                "http_status": h_resp.status_code,
                "passed": h_resp.status_code == 200 and h_resp.json().get("status") == "ok",
                "latency_ms": "",
                "detail": f"docs={h_resp.json().get('chromadb_document_count')}",
            }
        )

        # 2. Multi-image YOLO detection benchmark
        det_latencies: list[float] = []
        det_counts: list[int] = []
        for fname, img_bytes in samples:
            resp = client.post(
                "/api/v1/detection/predict?conf=0.25&save_annotated=false&include_base64=false",
                files={"file": (fname, img_bytes, "image/jpeg")},
            )
            payload = resp.json()
            ms = float(payload["inference_time_ms"])
            cnt = int(payload["summary"]["whitefly_count"])
            det_latencies.append(ms)
            det_counts.append(cnt)
            rows.append(
                {
                    "test_type": "local_real",
                    "case_name": f"yolo_detect:{fname}",
                    "http_status": resp.status_code,
                    "passed": resp.status_code == 200,
                    "latency_ms": round(ms, 2),
                    "detail": f"count={cnt}, max_conf={payload['summary']['max_confidence']}",
                }
            )

        # 3. RAG retrieval latency across 5 representative queries
        rag_queries = [
            "What are the symptoms and management practices of cotton whitefly?",
            "How can farmers monitor whitefly populations?",
            "What biological control methods are used against whitefly?",
            "What cultural practices help control whitefly?",
            "How does whitefly damage cotton plants?",
        ]
        rag_latencies: list[float] = []
        for q in rag_queries:
            chunks, rms = app.state.rag_service.retrieve(q, top_k=5)
            rag_latencies.append(rms)
            rows.append(
                {
                    "test_type": "local_real",
                    "case_name": f"rag_retrieve:{q[:38]}",
                    "http_status": "local",
                    "passed": len(chunks) == 5,
                    "latency_ms": round(rms, 2),
                    "detail": f"top1={chunks[0]['filename']} p.{chunks[0]['page']}",
                }
            )

        # 4. Failure & error-handling checks
        bad_img = client.post(
            "/api/v1/detection/predict",
            files={"file": ("corrupt.txt", b"not-an-image", "text/plain")},
        )
        rows.append(
            {
                "test_type": "local_real",
                "case_name": "invalid_image_rejected",
                "http_status": bad_img.status_code,
                "passed": bad_img.status_code == 400,
                "latency_ms": "",
                "detail": bad_img.json().get("detail"),
            }
        )

        no_key = client.post(
            "/api/v1/advisory",
            json={"question": "What is cotton whitefly?"},
        )
        rows.append(
            {
                "test_type": "local_real",
                "case_name": "missing_openrouter_key_503",
                "http_status": no_key.status_code,
                "passed": no_key.status_code == 503,
                "latency_ms": "",
                "detail": no_key.json().get("detail"),
            }
        )

        # 5. Mocked LLM detection-to-advisory consistency check (no live paid API call)
        orig_generate = app.state.llm_service.generate

        def fake_generate(system_prompt: str, user_prompt: str):
            assert "YOLOv8 detected 3 whitefly instance(s)" in user_prompt
            return (
                "Based on SLW booklet - May 2018.pdf (p. 15), manage moisture stress and avoid host crops.",
                "mock/integration-check",
                8.0,
            )

        app.state.llm_service.generate = fake_generate
        try:
            adv_ok = client.post(
                "/api/v1/advisory",
                json={
                    "question": "How should farmers manage cotton whitefly?",
                    "top_k": 5,
                    "location": "Multan, Punjab, Pakistan",
                    "detection_context": {
                        "whitefly_detected": True,
                        "whitefly_count": 3,
                        "max_confidence": 0.85,
                    },
                },
            )
            adv_data = adv_ok.json()
            rows.append(
                {
                    "test_type": "mocked_llm_with_real_rag",
                    "case_name": "detection_to_advisory_consistency",
                    "http_status": adv_ok.status_code,
                    "passed": adv_ok.status_code == 200 and adv_data["detection_context_used"]["whitefly_count"] == 3,
                    "latency_ms": adv_data.get("retrieval_time_ms"),
                    "detail": f"citations={len(adv_data.get('citations', []))}, model={adv_data.get('model_used')}",
                }
            )
        finally:
            app.state.llm_service.generate = orig_generate

    csv_path = EVAL_DIR / "integration_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["test_type", "case_name", "http_status", "passed", "latency_ms", "detail"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "total_cases": len(rows),
        "passed_cases": sum(1 for r in rows if r["passed"]),
        "failed_cases": sum(1 for r in rows if not r["passed"]),
        "detection_latency_ms": {
            "sample_count": len(det_latencies),
            "min": round(min(det_latencies), 2),
            "mean": round(sum(det_latencies) / len(det_latencies), 2),
            "p95": round(percentile(det_latencies, 95), 2),
            "max": round(max(det_latencies), 2),
            "images_with_detections": sum(1 for c in det_counts if c > 0),
        },
        "rag_retrieval_latency_ms": {
            "query_count": len(rag_latencies),
            "min": round(min(rag_latencies), 2),
            "mean": round(sum(rag_latencies) / len(rag_latencies), 2),
            "max": round(max(rag_latencies), 2),
        },
        "live_openrouter_llm_tested": False,
        "live_openrouter_note": (
            "Live OpenRouter API requests were intentionally skipped (no funded key configured)."
        ),
    }

    json_path = EVAL_DIR / "integration_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Integration evaluation saved:")
    print(f"  - {csv_path}")
    print(f"  - {json_path}")
    print("Detection latency (ms):", summary["detection_latency_ms"])
    print("RAG retrieval latency (ms):", summary["rag_retrieval_latency_ms"])
    print("Cases passed:", f"{summary['passed_cases']}/{summary['total_cases']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
