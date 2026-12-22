# Cotton Whitefly AI System — Quantitative Evaluation Report

**Project Root:** `D:\Cotton_Whitefly_FYP`  
**Evaluation Date:** 2026-12-09  
**Execution Mode:** Local CPU (`Python 3.14.4`, `torch 2.15.0+cpu`, `ultralytics 8.4.230`), zero retraining, zero embedding regeneration, zero paid OpenRouter calls.

---

## 1. Evaluation Design

| Area | Script | Data Used | Outputs Saved |
| :--- | :--- | :--- | :--- |
| **YOLO** | `evaluation/yolo/evaluate_yolo.py` | `models/best.pt` + extracted `whitefly_dataset/test/images` (142 images) | `yolo_metrics.json`, `yolo_metrics.csv`, `val_run/` plots |
| **RAG** | `evaluation/rag/evaluate_rag.py` | `rag/vector_db_restored/` (7,286 vectors) + 15 questions from `cotton_rag_evaluation_results.csv` | `rag_retrieval_evaluation.csv`, `rag_evaluation_summary.json`, `ground_truth_annotations.csv` |
| **Integration** | `evaluation/integration/evaluate_integration.py` | FastAPI `TestClient` + 10 labeled test images + 5 RAG queries + error checks | `integration_metrics.csv`, `integration_summary.json` |

---

## 2. Measured Results (Executed & Observed)

### A. YOLOv8n Detection Metrics (`models/best.pt`, `nc=1` `whitefly`)
Evaluated on `whitefly_dataset/test/images` (`142` images, `25` background-only, `imgsz=640`, `device=cpu`):

| Source | Precision | Recall | mAP@50 | mAP@50-95 | Inference Speed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Local `best.pt` (`cpu`)** | `0.94820` | `0.99367` | `0.98369` | `0.68706` | `96.803 ms/img` (plus `2.841 ms` preprocess, `1.037 ms` postprocess) |
| **Colab Epoch-50 (`results.csv`)** | `0.94812` | `0.99367` | `0.98370` | `0.68713` | — |

- **Validation & Test Split Limitations:** Original `whitefly_dataset/data.yaml` sets both `val=test/images` and `test=test/images` (142 images), and Colab training used `val=False` during epochs 1–49 (running validation only at Epoch 50). Thus, there is no independent held-out validation split, and metrics reflect performance on the Roboflow `test/images` set rather than unseen Multan field imagery.
- **CPU Model Speed vs. API Latency Distinction:** Ultralytics `model.val()` reports pure model CPU speed (`96.803 ms/img` inference, `2.841 ms` preprocess, `1.037 ms` postprocess), whereas end-to-end API latency (`mean = 185.24 ms`) in Section 2C additionally includes HTTP multipart upload handling, PIL EXIF/RGB decoding, and JSON response serialization.

### B. RAG Restoration Reproducibility & Retrieval Diagnostics (15 Questions)
- **Restored Collection:** `cotton_knowledge`, `7,286` vectors (`sentence-transformers/all-MiniLM-L6-v2`, 384-D).
- **Exact Retrieval Reproducibility (Not Relevance):** **`15 / 15`** queries returned the **exact same top-5 sources in the exact same order** as the original Colab `cotton_rag_evaluation_results.csv`. This verifies **ChromaDB restoration fidelity**, NOT retrieval relevance (`Precision@5`, `Recall@5`, and `MRR@5` remain unmeasured pending manual labels).
- **Retrieval Latency (15 queries):** `min = 16.14 ms`, `mean = 20.71 ms`, `max = 34.66 ms`.
- **Mean Top-5 Cosine Distance:** `0.3298` across all 15 queries.
- **Root-Cause Diagnosis of Previous 15-Question Run:**
  - Historical status was `3 Success`, `12 Failed`, even though **all 15 queries retrieved 5 chunks**.
  - All 12 failures had empty/`None` answers caused by `openrouter/free` routing to reasoning models exceeding `max_tokens=500` or hitting OpenRouter's `429` free-models-per-day cap.
  - One historical `"Success"` (Question 13: *"How does humidity affect whitefly populations?"*) was a **false-positive success**: Cell 36 marked any non-empty string as `"Success"`, even though the LLM replied *"The provided context does not contain information on how humidity affects whitefly populations. It only states that moisture stress increases whitefly severity..."* Locally measured cosine distance confirms Q13 had the weakest dense match among all 15 queries (`top_1_distance = 0.4365`, `mean_distance = 0.4433`), despite `"humidity"` appearing in `79` chunks (`"relative humidity"` in `41` chunks) in the corpus — demonstrating a dense-retrieval ranking miss (candidate for hybrid BM25 + dense reranking).

### C. Integration & API Latency Metrics (`19 / 19` Cases Passed)
- **End-to-End API Detection Latency (10 labeled test images via `POST /api/v1/detection/predict`):**
  - `min = 147.05 ms`, `mean = 185.24 ms`, `p95 = 313.69 ms`, `max = 313.69 ms` (`10 / 10` images had detections; measured separately from raw Ultralytics CPU `model.val()` inference speed).
- **RAG Retrieval Latency (5 queries):** `min = 24.80 ms`, `mean = 28.54 ms`, `max = 36.59 ms`.
- **Failure & Error Guards (Real Local Execution):**
  - `GET /health` -> `200 OK`
  - Invalid upload -> `400 Bad Request`
  - Missing `OPENROUTER_API_KEY` on `/api/v1/advisory` -> `503 Service Unavailable`
- **Detection-to-Advisory Consistency (Mocked LLM + Real ChromaDB):** `200 OK` verifying `detection_context` (`whitefly_count=3`) reached the LLM prompt and retrieved citations returned.

---

## 3. Pending Manual & Live-LLM Evaluation (Not Yet Measured)

1. **RAG Ground-Truth IR Metrics (`Precision@5`, `Recall@5`, `MRR@5`):**
   - Currently `null` (`0 / 15` annotated) because `evaluation/rag/ground_truth_annotations.csv` contains no human-labeled `relevant_sources` or `reference_answer` entries. No relevance labels were fabricated.
2. **RAG Generation Metrics (Faithfulness, Answer Correctness, Citation Accuracy, RAGAS):**
   - `live_llm_generation_metrics_tested = false`. Requires a funded/active `OPENROUTER_API_KEY` in `.env` plus human-authored `reference_answer` annotations.
3. **Unseen Multan Field Image Generalization:**
   - Recommended future collection of real smartphone images from Multan cotton fields (separate from the Roboflow `test/images` split).
