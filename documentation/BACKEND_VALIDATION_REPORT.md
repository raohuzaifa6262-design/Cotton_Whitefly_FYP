# Cotton Whitefly AI System — Backend Validation Report

**Project Root:** `D:\Cotton_Whitefly_FYP`  
**Validation Date:** 2026-12-09  
**Python Environment:** `D:\Cotton_Whitefly_FYP\.venv` (`Python 3.14.4`, `torch 2.15.0+cpu`, CUDA unavailable)

---

## 1. Project Architecture

The backend integrates three core components behind a FastAPI REST service:
1. **YOLOv8n Whitefly Detector (`models/best.pt`)** — Single-class (`whitefly`) CPU inference on uploaded leaf/plant images, returning bounding boxes, confidence scores, counts, and optional annotated PNGs. Visual detections serve as supporting pest-observation evidence and do **not** diagnose plant diseases.
2. **ChromaDB RAG Layer (`rag/vector_db_restored/`)** — Restored persistent `cotton_knowledge` collection (7,286 precomputed 384-D normalized `all-MiniLM-L6-v2` vectors) queried via cosine distance (`top_k=5` default) with original PDF filename and page metadata.
3. **OpenRouter LLM Advisory Layer (`backend/app/services/llm_service.py` + `advisory_service.py`)** — Combines retrieved agricultural chunks, target region (`Multan, Punjab, Pakistan`), and optional YOLO detection summary into a strict grounding prompt prohibiting fabricated agricultural facts or pesticide doses.

All heavy models (`YOLO`, `SentenceTransformer`, `ChromaDB PersistentClient`) are initialized once in FastAPI `lifespan` (`backend/app/main.py`) rather than per request.

---

## 2. Backend Folder Structure

```text
D:\Cotton_Whitefly_FYP\
├── models\best.pt                                  (6,506,602 bytes)
├── rag\
│   ├── documents\
│   │   ├── cotton_whitefly_chunks.jsonl            (7,626,365 bytes)
│   │   ├── document_extraction_report.csv          (3,476 bytes)
│   │   └── cotton_rag_evaluation_results.csv       (4,955 bytes)
│   ├── embeddings\embeddings.npy                   (11,191,424 bytes)
│   ├── metadata\
│   │   ├── ids.json                                (100,894 bytes)
│   │   ├── documents.json                          (6,453,726 bytes)
│   │   ├── metadatas.json                          (426,882 bytes)
│   │   └── project_info.json                       (223 bytes)
│   └── vector_db_restored\                         (chroma.sqlite3 + HNSW index)
├── scripts\restore_assets.py
├── backend\
│   ├── __init__.py
│   ├── app\
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── api\
│   │   │   ├── __init__.py
│   │   │   ├── dependencies.py
│   │   │   └── endpoints\
│   │   │       ├── __init__.py
│   │   │       ├── health.py
│   │   │       ├── detection.py
│   │   │       └── advisory.py
│   │   ├── core\
│   │   │   ├── __init__.py
│   │   │   ├── config.py
│   │   │   └── logging.py
│   │   ├── schemas\
│   │   │   ├── __init__.py
│   │   │   ├── health.py
│   │   │   ├── detection.py
│   │   │   └── advisory.py
│   │   └── services\
│   │       ├── __init__.py
│   │       ├── yolo_service.py
│   │       ├── rag_service.py
│   │       ├── llm_service.py
│   │       └── advisory_service.py
│   └── tests\
│       ├── __init__.py
│       └── test_api.py
├── .env.example
├── .gitignore
└── requirements.txt
```

---

## 3. YOLO Model Validation

- **Checkpoint Path:** `D:\Cotton_Whitefly_FYP\models\best.pt` (extracted read-only from `existing_work/YOLO/zip_backup/project_backup(YOLOv8n).zip` -> `runs/whitefly/yolov8n-2/weights/best.pt`; no retraining performed).
- **Model Architecture & Classes:** `YOLOv8n` (`ultralytics==8.4.230`), 1 class `{0: 'whitefly'}`.
- **Lifecycle & Failure Handling:**
  - Loaded once at startup in `lifespan`.
  - If `best.pt` is missing, startup logs the error and `/health` reports `status="degraded"`, `yolo_ready=False`, while `/api/v1/detection/predict` returns HTTP `503`.
  - Invalid/corrupted image uploads return HTTP `400` (`"Uploaded file is not a valid image."`).
- **Observed Inference Test (Standalone & Live FastAPI Server):**
  - Sample labeled test image from backup ZIP: `16_jpg.rf.ae0c7155c48707f04dad1d32b55c0394.jpg` (`900x900`)
  - Confidence threshold: `0.25`, device: `cpu`
  - Standalone inference time: `298.0 ms`; Live HTTP endpoint inference time: `360.38 ms`
  - Result: `whitefly_detected=True`, `whitefly_count=1`, `class_name="whitefly"`, `confidence=0.8166`, `bbox={"x1": 127.96, "y1": 107.68, "x2": 811.49, "y2": 794.64}`

---

## 4. RAG Restoration Results

Executed via `scripts/restore_assets.py` without modifying original ZIP backups, without re-extracting PDFs, and without recomputing embeddings:
- **Source Archive:** `existing_work/RAG/zip_backup/Cotton_Whitefly_RAG_Backup.zip`
- **Target Directory:** `D:\Cotton_Whitefly_FYP\rag\vector_db_restored\` (`chroma.sqlite3`: 64,724,992 bytes + HNSW index files)
- **Batch Ingestion:** 7,286 records inserted in batches of 500 using precomputed `embeddings.npy`.
- **Empty/Missing Collection Protection:** `RAGService.load()` uses `client.get_collection("cotton_knowledge")` (never `get_or_create_collection`) and explicitly rejects collections with `count <= 0`. Verified via unit test (`test_rag_service_refuses_empty_collection`).

---

## 5. Embedding Validation

Validated directly from `rag/metadata/` and `rag/embeddings/embeddings.npy`:
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **IDs:** `7,286` (`7,286` unique, `0` duplicates)
- **Documents:** `7,286` (`0` empty/missing)
- **Metadata Records:** `7,286` (`0` missing; all contain `filename` and `page`)
- **Embedding Array:** shape `(7,286, 384)`, dtype `float32`, `0` NaNs, `0` Infs
- **L2 Norm Range:** `[1.000000, 1.000000]`

---

## 6. ChromaDB Collection Validation

- **Collection Name:** `cotton_knowledge`
- **Distance Metric:** Cosine (`hnsw:space: cosine`)
- **Restored Record Count:** `7,286` (verified via `collection.count()` and `GET /health`)

---

## 7. Retrieval Test Examples

Query tested directly against `RAGService.retrieve(..., top_k=5)`:

> `"What are the symptoms and management practices of cotton whitefly?"`

- **Observed Retrieval Latency:** `29.18 ms`
- **Top 5 Returned Chunks:**
  1. `SLW booklet - May 2018.pdf` (p. 15) — `cos_dist=0.2936`, `similarity=0.7064`
  2. `DAN84C_Executive_Summary.pdf` (p. 1) — `cos_dist=0.2977`, `similarity=0.7023`
  3. `Cotton Pest Management Guide 2021 LR-2_0.pdf` (p. 53) — `cos_dist=0.3018`, `similarity=0.6982`
  4. `SLW booklet - May 2018.pdf` (p. 2) — `cos_dist=0.3129`, `similarity=0.6871`
  5. `Cotton Pest Management Guide 2021 LR-2_0.pdf` (p. 9) — `cos_dist=0.3240`, `similarity=0.6760`

All 5 results contained non-empty agricultural text and valid `(filename, page)` metadata.

---

## 8. API Endpoint Descriptions

| Method & Path | Purpose | Success Response | Error / Guard Behavior |
| :--- | :--- | :--- | :--- |
| `GET /health` | Service readiness check | `200 OK` (`status`: `"ok"` or `"degraded"`, `yolo_ready`, `yolo_classes`, `chromadb_ready`, `chromadb_document_count`, `llm_configured`, `device`) | Reports `"degraded"` if YOLO or ChromaDB failed to load or collection is empty |
| `POST /api/v1/detection/predict` | Whitefly object detection on uploaded image | `200 OK` (`summary`, `detections` with `class_name`, `confidence`, `bbox`, optional `annotated_image_base64`, `disclaimer`) | `400` on invalid image; `413` if `> MAX_UPLOAD_SIZE_MB`; `503` if YOLO unavailable |
| `POST /api/v1/advisory` | Detection-aware RAG + LLM agricultural advice | `200 OK` (`answer`, `citations`, `cited_sources_verified`, `detection_context_used`, `model_used`, `warnings`, `disclaimer`) | Safe insufficient-evidence response if 0 chunks retrieved; `503` if RAG unready or `OPENROUTER_API_KEY` missing; `502` on upstream LLM error |

---

## 9. Environment Configuration

- `.env` is **not present** in `D:\Cotton_Whitefly_FYP` (no live `OPENROUTER_API_KEY` configured yet).
- `.env.example` documents: `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `OPENROUTER_MODEL`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `API_HOST`, `API_PORT`, `TARGET_DISTRICT`, `YOLO_CONF_THRESHOLD`, `YOLO_IOU_THRESHOLD`, `RAG_DEFAULT_TOP_K`.
- `.gitignore` excludes `.env`, `.venv/`, `__pycache__/`, `rag/vector_db_restored/`, and `results/detection/*.png|*.jpg` while preserving `models/best.pt`, `existing_work/`, `rag/embeddings/`, `rag/metadata/`, and `rag/documents/`.

---

## 10. Pytest Results

Executed from `D:\Cotton_Whitefly_FYP` with `D:\Cotton_Whitefly_FYP\.venv\Scripts\python.exe`:
- `pytest backend/tests/test_api.py -v`: **10 passed, 0 failed, 0 skipped** in `19.23s` (1 ChromaDB telemetry deprecation warning).
- `pytest -v`: **10 passed, 0 failed, 0 skipped** in `20.14s`.

Test coverage breakdown:
- **Real local execution:** `test_health_endpoint`, `test_rag_retrieval_symptoms_and_management`, `test_detection_predict_valid_image`, `test_detection_predict_invalid_image`, `test_missing_model_and_missing_chromadb_handle_gracefully`, `test_rag_service_refuses_empty_collection`, `test_advisory_missing_api_key_returns_503`, `test_llm_service_rejects_placeholder_key`.
- **Mock-tested:** `test_advisory_empty_retrieval_returns_insufficient_evidence` (mocked empty retrieval) and `test_advisory_with_mocked_llm_and_real_retrieval` (real ChromaDB retrieval + mocked `LLMService.generate`).

---

## 11. Swagger & Live Uvicorn Testing Results

Started `uvicorn backend.app.main:app --host 127.0.0.1 --port 8000` and issued real HTTP requests via `httpx` before terminating the server process cleanly:
- `GET /health` -> `200 OK` (`status='ok'`, `chromadb_document_count=7286`, `yolo_ready=True`, `llm_configured=False`)
- `GET /docs` -> `200 OK` (Swagger UI served)
- `GET /openapi.json` -> `200 OK` (paths: `/health`, `/api/v1/detection/predict`, `/api/v1/advisory`)
- `POST /api/v1/detection/predict` (valid test JPG) -> `200 OK` (`1` whitefly, `confidence=0.8166`, `inference_time_ms=360.38`)
- `POST /api/v1/detection/predict` (invalid text file) -> `400 Bad Request`
- `POST /api/v1/advisory` (no `OPENROUTER_API_KEY`) -> `503 Service Unavailable`

---

## 12. Known Limitations

1. **No Live OpenRouter Call Tested:** Because `.env` has no `OPENROUTER_API_KEY`, live end-to-end OpenRouter generation has **not** been tested yet (advisory generation was verified via mocked LLM + real ChromaDB retrieval).
2. **Corpus Geography Mix:** Dominant whitefly management PDFs include Australian guides (`SLW booklet - May 2018.pdf`, `Cotton Pest Management Guide 2021 LR-2_0.pdf`); the prompt instructs the LLM to note regional differences for Multan, Pakistan.
3. **3 Unextracted Scanned PDFs in Source Backup:** `4241.pdf`, `Policy_Memo_for_Sustainable_Agriculture_Policy_Dialogue_at_MNSUAM.pdf`, and `Agfact-P5.3.5-Temperature-requirements-for-cotton.pdf` had 0 extractable text in the original Colab extraction.
4. **Local CPU Execution:** PyTorch runs on CPU (`2.15.0+cpu`), giving ~300–360 ms per image for YOLOv8n inference.
5. **Startup Network Call:** `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")` makes a lightweight Hugging Face Hub metadata check on startup when online (loads cached weights in `<1s`).

---

## 13. Remaining Work

1. Create `.env` locally with a valid `OPENROUTER_API_KEY` and preferred `OPENROUTER_MODEL`, then run a live smoke test of `POST /api/v1/advisory`.
2. Build and test the Streamlit frontend (`frontend/app.py`) against the FastAPI backend.
3. Build the quantitative evaluation harnesses under `evaluation/yolo/`, `evaluation/rag/`, and `evaluation/integration/`.
