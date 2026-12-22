# Cotton Whitefly Detection and AI-Based Agricultural Advisory System — Complete Technical Audit

**Project Directory:** `D:\Cotton_Whitefly_FYP`  
**Original Backup Source:** `D:\FYP(venture_Spark)`  
**Audit Date:** 2026-12-09  
**Target Domain:** Cotton Whitefly Detection & Evidence-Grounded Agricultural Advisory (Target District: Multan, Pakistan)

---

## Executive Summary

A full, read-only inspection of `D:\Cotton_Whitefly_FYP` and `D:\FYP(venture_Spark)` confirms that **both core ML/NLP research components (YOLOv8n pest detector and RAG vector knowledge base) were built and backed up from Google Colab**, while the **local repository (`D:\Cotton_Whitefly_FYP`) is currently an empty application scaffold** with a pre-configured Python 3.14.4 CPU virtual environment (`.venv`).

Key findings from verifying actual files (rather than relying on assumptions):

1. **Original backups are intact and verified identical** between `D:\FYP(venture_Spark)` and `D:\Cotton_Whitefly_FYP\existing_work\`.
2. **YOLOv8n (`best.pt`) is a valid 1-class (`whitefly`) detection model** trained for 50 epochs on Colab Tesla T4 (`mAP50=0.9837`, `mAP50-95=0.68713`, `Precision=0.94812`, `Recall=0.99367`), **however**, training used `val=False` (metrics computed only at epoch 50) and `val: test/images` (no separate validation split).
3. **RAG vector export (`chroma_export/`) is complete and mathematically clean**: 7,286 chunks, 7,286 unique IDs, 7,286 non-empty documents, 7,286 metadata records, and `(7286, 384)` `float32` L2-normalized embeddings (`all-MiniLM-L6-v2`) with zero NaN/Inf values. However, **the native persisted ChromaDB directory (`chroma_cotton_db`) was not included in the backup**, requiring local restoration into `D:\Cotton_Whitefly_FYP\rag\vector_db_restored\`.
4. **The 12/15 RAG evaluation failures were caused by LLM API routing & token/rate-limit bugs — NOT broken retrieval.** Every single one of the 15 evaluation questions successfully retrieved 5 relevant chunks from ChromaDB. Twelve answers returned `None` because `MODEL_NAME = "openrouter/free"` routed to reasoning models (e.g., `nvidia/nemotron-3.5-lightning:free`) whose reasoning tokens consumed the `max_tokens=500` budget before generating `message.content`, combined with OpenRouter's free-tier daily limit (`429 RateLimitError`, 50 requests/day).
5. **Local `.venv` is healthy (`pip check` passed with 0 errors)** on Python 3.14.4 (`torch 2.15.0+cpu`, `ultralytics 8.4.230`, `chromadb 1.5.9`, `sentence-transformers 6.3.0`, `fastapi 0.165.2`, `streamlit 1.68.0`, `openai 3.66.0`), but **`PyMuPDF` (`fitz`) and `ragas` are not installed**, and **CUDA is unavailable locally**.

---

## Part A — Existing Work Inventory

### 1. Workspace Scaffold (`D:\Cotton_Whitefly_FYP`)

| Path | Status | Details |
| :--- | :--- | :--- |
| `D:\Cotton_Whitefly_FYP\.venv\` | Populated | Python 3.14.4 (64-bit), 160 installed packages, CPU-only PyTorch |
| `D:\Cotton_Whitefly_FYP\existing_work\YOLO\zip_backup\project_backup(YOLOv8n).zip` | Present (181,940,304 bytes) | SHA-256 identical to `D:\FYP(venture_Spark)\project_backup(YOLOv8n).zip` |
| `D:\Cotton_Whitefly_FYP\existing_work\RAG\zip_backup\Cotton_Whitefly_RAG_Backup.zip` | Present (22,157,299 bytes) | SHA-256 identical to `D:\FYP(venture_Spark)\Cotton_Whitefly_RAG_Backup.zip` |
| `D:\Cotton_Whitefly_FYP\existing_work\YOLO\extracted\` | Empty directory | Not yet extracted |
| `D:\Cotton_Whitefly_FYP\existing_work\RAG\extracted\` | Empty directory | Not yet extracted |
| `D:\Cotton_Whitefly_FYP\backend\` | Empty scaffold | Contains empty `app/api/endpoints`, `app/core`, `app/models`, `app/schemas`, `app/services`, `app/utils`, `tests` |
| `D:\Cotton_Whitefly_FYP\frontend\` | Empty scaffold | Contains empty `assets/`, `components/` |
| `D:\Cotton_Whitefly_FYP\evaluation\` | Empty scaffold | Contains empty `yolo/`, `rag/`, `integration/` |
| `D:\Cotton_Whitefly_FYP\results\` | Empty scaffold | Contains empty `detection/`, `advisory/`, `reports/` |
| `D:\Cotton_Whitefly_FYP\documentation\` | Empty scaffold | Target for this audit |
| `D:\Cotton_Whitefly_FYP\scripts\` | Empty directory | No scripts created yet |
| `D:\Cotton_Whitefly_FYP\README.md` | Present (53 lines) | Documents scaffold status and planned architecture |
| `D:\Cotton_Whitefly_FYP\requirements.txt` | Present (26 lines) | Provisional pinned package list (see Part D) |
| `D:\Cotton_Whitefly_FYP\.env.example` | Present (6 lines) | Placeholder `OPENAI_API_KEY`, `LLM_MODEL`, `API_HOST`, `API_PORT` (mismatch with OpenRouter) |
| `D:\Cotton_Whitefly_FYP\.gitignore` | Present (31 lines) | Excludes `.venv/`, `.env`, caches, logs |

### 2. Original Source & Backup Directory (`D:\FYP(venture_Spark)`)

| File | Size | Contents / Role |
| :--- | :--- | :--- |
| `project_backup(YOLOv8n).zip` | 181,940,304 bytes | Full Colab `/content` snapshot: `Cotton_Whitefly_YOLOv8.ipynb`, `yolov8n.pt`, nested `Bemisia-tabaci-liriomyza-huidobrensis.v1i.yolov8.zip`, processed 1-class `whitefly_dataset/`, `runs/whitefly/yolov8n/`, `runs/whitefly/yolov8n-2/`, `runs/detect/predict..predict-5/` (2,490 ZIP entries total) |
| `Cotton_Whitefly_YOLOv8.ipynb` | 874,266 bytes | SHA-256 identical to the notebook inside `project_backup(YOLOv8n).zip` (11 cells, with outputs) |
| `Bemisia-tabaci-liriomyza-huidobrensis.v1i.yolov8.zip` | 79,951,290 bytes | Original 2-class Roboflow dataset (`train`: 1,072 images/labels, `test`: 142 images/labels) |
| `Cotton_Whitefly_RAG_Backup.zip` | 22,157,299 bytes | Full Colab RAG export: `Cotton_Whitefly_RAG_FYP.ipynb` (41 cells), `project_info.json`, `cotton_chunks.csv`, `cotton_rag_evaluation_results.csv`, `chroma_export/` (4 files), `rag_work/` (4 files) |
| `Rag.zip` | 170,642,779 bytes | Raw PDF corpus: 59 non-directory files (`Rag/raw/`: 42 PDFs + 1 `.crdownload`; `Rag/research papers/`: 16 PDFs) |
| `QUESTION.docx` | 14,368 bytes | Sample Q&A transcript copied from Cell 27 output of the RAG notebook |

---

## Part B — YOLOv8 Technical Analysis

### 1. Model Architecture & Checkpoint
- **Architecture:** `YOLOv8n` (`ultralytics.nn.tasks.DetectionModel`), standard nano backbone (`Conv`, `C2f`, `SPPF`, depth_multiple `0.33`, width_multiple `0.25`, 3-channel input).
- **Checkpoint Location:** `runs/whitefly/yolov8n-2/weights/best.pt` (6,506,602 bytes) inside `project_backup(YOLOv8n).zip`. Also present: `last.pt` (6,506,602 bytes; SHA-256 differs from `best.pt` due to checkpoint metadata/state differences).
- **Training Environment:** Google Colab with Python 3.13.16, `ultralytics==8.4.230`, `torch==2.14.1+cu130`, Tesla T4 GPU (14,913 MiB VRAM).
- **Note on `runs/whitefly/yolov8n/`:** An earlier failed/interrupted CPU attempt (`batch=8`, `device=cpu`, no `weights/` saved). The completed training run is `runs/whitefly/yolov8n-2/` (`epochs=50`, `batch=16`, `imgsz=640`, `device=0`, `amp=True`, `optimizer=auto`, `seed=0`).

### 2. Number of Classes & Label Preparation
- **Trained Checkpoint Classes:** `nc = 1`, `names = {0: 'whitefly'}` (verified directly via `torch.load` on `best.pt` and `whitefly_dataset/data.yaml`).
- **Standalone Dataset Discrepancy (Verified):**
  - `Bemisia-tabaci-liriomyza-huidobrensis.v1i.yolov8.zip` has `nc = 2` (`0: '- mosca blanca - 2023-11-07 10-25pm'`, `1: 'liriomyza huidobrensis'`), with `train` (1,072 labels: 1,361 class-0, 70 class-1; 1,395 boxes + 36 polygons) and `test` (142 labels: 158 class-0, 26 class-1; 179 boxes + 5 polygons).
  - Cell 3 of `Cotton_Whitefly_YOLOv8.ipynb` filtered out all class-1 annotations (70 train, 26 test) and converted polygons to axis-aligned bounding boxes (36 train, 5 test), leaving `whitefly_dataset/`:
    - `train`: 1,072 images/labels, **1,361** `whitefly` boxes (65 empty/background label files).
    - `test`: 142 images/labels, **158** `whitefly` boxes (25 empty/background label files).

### 3. Input Image Requirements & Inference Procedure
- **Input Requirements:** Standard RGB/BGR images (`JPG`, `JPEG`, `PNG`, `WEBP` via Pillow/OpenCV); Ultralytics automatically letterboxes inputs to `imgsz=640` (stride 32).
- **Local Inference Procedure:** Load `models/best.pt` once at service startup via `ultralytics.YOLO(model_path)`. Pass `device="cpu"` explicitly (since `torch.cuda.is_available()` is `False` locally).
- **Output Format:** Ultralytics `Results` object per image:
  - Bounding boxes: `results[0].boxes.xyxy` (`[x1, y1, x2, y2]` in original pixel coordinates)
  - Confidence scores: `results[0].boxes.conf` (`0.0`–`1.0`)
  - Class IDs & labels: `results[0].boxes.cls` (`0`) mapped via `model.names` (`{0: 'whitefly'}`)
  - Annotated visualization: `results[0].plot()` returning BGR `numpy.ndarray` (convertible to PNG/JPEG bytes or saved to `results/detection/`).

### 4. Confidence Threshold
- Cells 7 & 8 of `Cotton_Whitefly_YOLOv8.ipynb` ran sample inference using **`conf=0.05`** (extremely permissive; produced 8 detections on `image1.jpg` and 1 detection on `download.jpg`).
- Ultralytics' standard default is `conf=0.25` (with NMS `iou=0.7`). Using `0.05` in production will likely cause substantial false positives on noisy cotton leaf images. The backend should expose `conf` as a configurable parameter (recommended starting default `0.25`, calibrated against the PR curve in `evaluation/yolo/`).

### 5. Existing Evaluation Metrics & Limitations
In `runs/whitefly/yolov8n-2/results.csv` and `best.pt` (`train_metrics`):
- **Epochs 1–49:** All validation metrics and val losses are `0` because `val=False` was passed to `model.train()`.
- **Epoch 50 (final validation on `test/images`):**
  - **Precision (B):** `0.94812`
  - **Recall (B):** `0.99367`
  - **mAP@50 (B):** `0.9837`
  - **mAP@50-95 (B):** `0.68713`
  - **Validation Losses:** `box_loss=0.99302`, `cls_loss=0.46105`, `dfl_loss=1.42607`
- **Training artifacts saved in `runs/whitefly/yolov8n-2/`:** `results.png`, `BoxF1_curve.png`, `BoxPR_curve.png`, `BoxP_curve.png`, `BoxR_curve.png`, `confusion_matrix.png`, `confusion_matrix_normalized.png`, `labels.jpg`, and validation batch prediction images.

**Technical Limitations Identified:**
1. **Validation/Test Split Leakage:** `whitefly_dataset/data.yaml` sets `val: test/images` and `test: test/images` (the original Roboflow export lacked a `valid/` folder). Thus, reported metrics are measured on the same 142 test images, with no held-out unseen test set.
2. **No Best-Epoch Selection During Training:** Because `val=False`, Ultralytics could not track validation fitness across epochs 1–49 (`best_fitness=None` until epoch 50).
3. **Single-Class Scope:** Detects `whitefly` only. It cannot classify whitefly life stages (egg/nymph/adult), count other pests (`liriomyza` was stripped), or diagnose cotton leaf curl virus (CLCuV) / nutrient deficiency.
4. **Domain Shift Risk:** Source dataset (`inicteluni/bemisia-tabaci-liriomyza-huidobrensis`, CC BY 4.0) is not specifically Multan cotton field imagery; lighting, camera distance, and leaf backgrounds in farmer-uploaded smartphone photos may reduce real-world recall/precision.

---

## Part C — RAG Technical Analysis

### 1. PDF Corpus & Text Extraction
- **Source Corpus (`Rag.zip`):** 59 files in two folders:
  - `Rag/raw/`: 42 `.pdf` files + **1 incomplete download** (`better_management_practices_for_cotton_cultivation.pdf.crdownload`, 16.5 MB — skipped by `.endswith(".pdf")`).
  - `Rag/research papers/`: 16 `.pdf` files.
- **Extraction Tool & Outcome:** PyMuPDF (`fitz`) in Colab extracted text from **55 of 58 PDFs** (1,949 pages in memory; `extracted_pages.jsonl` has 1,949 JSON records, though `.splitlines()` splits a Unicode separator inside one record into 1,950 lines).
- **Failed / Scanned PDFs (0 characters extracted — flagged `"Needs OCR or manual inspection"`):**
  1. `4241.pdf` (6 pages)
  2. `Policy_Memo_for_Sustainable_Agriculture_Policy_Dialogue_at_MNSUAM.pdf` (5 pages — **notable because MNSUAM is located in Multan!**)
  3. `Agfact-P5.3.5-Temperature-requirements-for-cotton.pdf` (4 pages)
- **Cleaning (`cleaned_pages.jsonl`):** Collapsed whitespace (`\s+ -> ' '`), stripped control characters `[\x00-\x08\x0b\x0c\x0e-\x1f]`, and kept pages with `len > 100`, yielding **1,879 cleaned pages**.

### 2. Chunking, Embeddings & Export Validation
- **Chunking Strategy:** Character-level sliding window (`CHUNK_SIZE = 1000`, `CHUNK_OVERLAP = 200`, step `800`), keeping chunks with `len(chunk.strip()) > 100`.
  - Total chunks: **7,286** (`raw`: 6,331 across 39 PDFs; `research_papers`: 955 across 16 PDFs).
  - Observed character length: min `101`, max `1,000`, mean `867.9`.
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` with `normalize_embeddings=True`, `batch_size=32`, cast to `float32`.
- **Export Verification (`Cotton_Whitefly_RAG_Backup.zip -> chroma_export/`):**
  - `ids.json`: **7,286** IDs (`chunk_0` to `chunk_7285`), **7,286 unique**, 0 duplicates.
  - `documents.json`: **7,286** strings, 0 empty/null.
  - `metadatas.json`: **7,286** dicts, 0 null, schema strictly `{'filename': str, 'page': int}`. *(Note: `source_type`, `chunk_number`, and original semantic IDs `<file>_p<page>_c<n>` exist in `cotton_chunks.csv` / `cotton_whitefly_chunks.jsonl`, but were not stored in ChromaDB metadata).*
  - `embeddings.npy`: shape **`(7286, 384)`**, dtype **`float32`**, **0 NaNs**, **0 Infs**, L2 norm min/max/mean = **`1.000000`** (pre-normalized).

### 3. ChromaDB Restoration Approach
- Because `/content/chroma_cotton_db` was not backed up, ChromaDB must be restored **from `chroma_export/` into `D:\Cotton_Whitefly_FYP\rag\vector_db_restored\`** without re-extracting PDFs or recomputing embeddings:
  1. Initialize `chromadb.PersistentClient(path=r"D:\Cotton_Whitefly_FYP\rag\vector_db_restored")`.
  2. Create collection `cotton_knowledge` with `metadata={"hnsw:space": "cosine"}` (matching Cell 17 of the notebook). Do not silently delete if already populated.
  3. Insert in batches of 500 using pre-computed `embeddings.npy` (`tolist()`), `ids.json`, `documents.json`, and `metadatas.json`.
  4. Verify `collection.count() == 7286` and execute smoke-test queries to verify top-k retrieval and cosine distances.

### 4. Retrieval Logic, Similarity Metric & Metadata
- **Query Encoding:** `embedding_model.encode([question], normalize_embeddings=True).tolist()`.
- **Collection Query:** `collection.query(query_embeddings=..., n_results=top_k, include=["documents", "metadatas", "distances"])` with `top_k=5`.
- **Similarity Metric:** Cosine distance (`hnsw:space = "cosine"`). With L2-normalized vectors, `distance = 1 - cosine_similarity` (range `0.0` identical to `2.0` opposite).
- **Returned Metadata:** `filename` (PDF filename) and `page` (1-indexed page number), formatted into `SOURCE i` blocks for the prompt.

### 5. LLM Integration & Citation Generation
- **Client:** `openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=...)` using `MODEL_NAME = "openrouter/free"`, `temperature=0.2`, `max_tokens=500`.
- **Grounding Prompt:** System message (`"You are a careful agricultural research assistant."`) + user prompt instructing the model to answer ONLY from context, never invent agricultural facts or pesticide doses, state when information is unavailable, and cite PDF filenames + page numbers.
- **Citation Mechanism:** Purely prompt-driven inline citations; there is currently **no structured JSON citation schema or post-generation verification** checking that cited `(filename, page)` pairs actually appear in the retrieved top-k chunks.

### 6. Root-Cause Audit of Existing Evaluation (`cotton_rag_evaluation_results.csv`)
Inspecting `Cotton_Whitefly_RAG_FYP.ipynb` (Cells 25–38) and `cotton_rag_evaluation_results.csv` reveals the exact reasons behind the **3 Success / 12 Failed** result:

1. **Retrieval Actually Worked on All 15 Questions:** Every row in `cotton_rag_evaluation_results.csv` contains 5 retrieved PDF + page citations.
2. **Primary Failure Cause — Reasoning Model `max_tokens` Exhaustion:** Setting `model="openrouter/free"` dynamically routes requests to random free models, including reasoning models (observed in Cell 35: `nvidia/nemotron-3.5-lightning:free`, which used **567 reasoning tokens** out of 670 total completion tokens). In `ask_rag()`, `max_tokens=500` was too small; when a reasoning model spent all 500 tokens thinking, `response.choices[0].message.content` returned `None` (observed directly in Cell 26 and Cell 30). When Cell 35 raised `max_tokens=1500`, it succeeded.
3. **Secondary Failure Cause — OpenRouter Free-Tier Rate Limit & Missing Error Handling:** Cell 38 failed with `RateLimitError: Error code: 429 - Rate limit exceeded: free-models-per-day` (`X-RateLimit-Limit: 50`, `X-RateLimit-Remaining: 0`). Furthermore, `ask_rag()` had no retry/backoff, fallback model list, or structured error return.
4. **Flawed Evaluation Metric:**
   - `cotton_rag_evaluation_template.csv` was saved with empty `reference_answer` and `relevant_sources` columns, causing Cell 33 (`precision_at_5`, `recall_at_5`, `mrr_at_5`) to output an **Empty DataFrame**.
   - Cell 36's `"Success"` status only checked whether `answer` was non-empty (`bool(answer)`). Consequently, Question 13 (*"How does humidity affect whitefly populations?"*) was marked `"Success"` even though the LLM answered *"The provided context does not contain information on how humidity affects whitefly populations."*
5. **Corpus Geography Mix:** While 230 chunks across 23 files mention **Multan** and 970 chunks across 30 files mention **Pakistan/Punjab**, several dominant whitefly management PDFs in top-k retrieval (e.g., `SLW booklet - May 2018.pdf`, `Cotton Pest Management Guide 2021 LR-2_0.pdf`, `Whitefly_Management5D.pdf`) are **Australian** guides. Without regional/contextual prompting, advice (especially sowing windows, varieties, or chemical registrations) may not align with Multan cotton agronomy.

---

## Part D — Dependency Compatibility Analysis

Inspected directly inside `D:\Cotton_Whitefly_FYP\.venv` (`Python 3.14.4`, `pip check` exit code 0 — no broken requirements).

| Component | Required / Target | Installed in `.venv` | `requirements.txt` | Import Test & Compatibility Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Python** | 3.14.x (existing venv) | `3.14.4` (MSC v.1944 64-bit) | — | Operational; newer minor version requires caution when adding C-extension packages |
| **PyTorch** | CPU runtime | `2.15.0+cpu` (`torchvision 0.29.2+cpu`) | `torch==2.15.0`, `torchvision==0.29.2` | **OK** (`cuda=False`, 4 CPU threads). Keep CPU pin; do not blindly upgrade |
| **Ultralytics** | YOLOv8 inference | `8.4.230` | `ultralytics==8.4.230` | **OK** — exact match with Colab training version (`8.4.230`) |
| **OpenCV / Pillow** | Image preprocessing/plotting | `opencv-python 5.1.0.95`, `pillow 13.0.0` | `Pillow==13.0.0` | **OK** (`opencv-python` is transitive; recommend pinning explicitly) |
| **FastAPI / Uvicorn** | REST Backend | `fastapi 0.165.2`, `uvicorn 0.56.0` | `fastapi==0.165.2`, `uvicorn[standard]==0.56.0` | **OK** (with `python-multipart==0.0.34`, `pydantic==2.14.4`, `pydantic-settings==2.16.4`) |
| **ChromaDB** | Local vector DB | `chromadb 1.5.9` | `chromadb==1.5.9` | **OK** (with `onnxruntime 1.32.0`) |
| **Sentence Transformers** | Query embedding | `sentence-transformers 6.3.0` | `sentence-transformers==6.3.0` | **OK** (with `transformers 5.27.0`) |
| **NumPy / Pandas** | Array & data handling | `numpy 2.5.5`, `pandas 3.1.2` | *Not listed directly* | **OK** (installed transitively; recommend adding explicit pins to match `.venv`) |
| **PyMuPDF (`fitz`)** | PDF parsing (notebook) | **NOT INSTALLED** | *Not listed* (`pypdf==7.3.1` listed instead) | **MISSING** (`ModuleNotFoundError: No module named 'fitz'`). Not required for ChromaDB restoration/runtime, only if re-processing raw PDFs |
| **Streamlit** | Initial UI | `streamlit 1.68.0` | `streamlit==1.68.0` | **OK** |
| **OpenAI-compatible client** | OpenRouter API | `openai 3.66.0`, `httpx 0.29.0` | `langchain-openai==1.8.8`, `httpx==0.29.0` | **OK** (`openai` is transitive; recommend pinning `openai==3.66.0` explicitly) |
| **RAGAS** | RAG evaluation | **NOT INSTALLED** | *Not listed* | **MISSING** — must verify Python 3.14 wheel compatibility before installing if used |

---

## Part E — Missing Components

1. **Restored Assets & Workspace Extraction (Without Modifying Backups):**
   - Extract `best.pt` to `D:\Cotton_Whitefly_FYP\models\best.pt` (and optionally `last.pt` / `results.csv` / `args.yaml` into `existing_work/YOLO/extracted/` and `RAG` JSONLs/CSVs/PDFs into `existing_work/RAG/extracted/` or `rag/`).
   - Restore `chroma_export/` into `D:\Cotton_Whitefly_FYP\rag\vector_db_restored\` (collection `cotton_knowledge`) and validate all 7,286 vectors.
2. **Backend Service Layer (`D:\Cotton_Whitefly_FYP\backend\app\`):**
   - `core/config.py`: Pydantic settings aligned to OpenRouter (`OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `OPENROUTER_MODEL`, `YOLO_MODEL_PATH`, `CHROMA_DB_PATH`, `CHROMA_COLLECTION`, `EMBEDDING_MODEL`, `YOLO_CONF_THRESHOLD`).
   - `schemas/`: Request/response models for `/health`, `/api/v1/detection/predict`, and `/api/v1/advisory`.
   - `services/yolo_service.py`: Singleton model loader, image validation, CPU inference, bounding-box serialization, annotated image export.
   - `services/rag_service.py`: Singleton `SentenceTransformer` + `chromadb.PersistentClient` query returning scored chunks + `(filename, page)` metadata.
   - `services/llm_service.py`: OpenRouter client with reasoning-model-safe `max_tokens` (e.g., ≥1500) or non-reasoning free/paid model selection, empty-content guard, retry/backoff on `429`/`5xx`, and graceful error handling.
   - `services/advisory_service.py`: Combines optional YOLO detection summary (whitefly count, confidence range, bounding-box presence/absence) + user question + Multan cotton context into a grounded RAG prompt.
   - `main.py` & `api/endpoints/`: FastAPI lifespan initialization (warm-loading YOLO, MiniLM, and ChromaDB once), CORS, and structured error handlers.
3. **Frontend (`D:\Cotton_Whitefly_FYP\frontend\app.py`):**
   - Streamlit interface supporting image upload, calling `/api/v1/detection/predict`, displaying annotated image + detection metrics, agricultural question form (optionally coupled with detection results), calling `/api/v1/advisory`, and rendering grounded guidance + source PDF/page citations.
4. **Evaluation Datasets & Harnesses (`evaluation/`):**
   - Annotated RAG ground-truth set (`reference_answer` + `relevant_sources`) so retrieval (`Precision@k`, `Recall@k`, `MRR`) and generation quality (faithfulness, correctness, citation accuracy) can be measured.
   - Independent YOLO evaluation script and field-test image set (separate from training/Roboflow `test/images`).
   - Integration test suite (`backend/tests/` and `evaluation/integration/`).
5. **Configuration & Documentation:**
   - Update `.env.example` to reflect `OPENROUTER_API_KEY` instead of `OPENAI_API_KEY`.

---

## Part F — Technical Risks

| Risk Category | Severity | Description & Mitigation |
| :--- | :--- | :--- |
| **OpenRouter Free-Tier Limits & Reasoning Token Starvation** | **High** | `openrouter/free` caps at 50 req/day on free accounts (`429` error observed) and routes to reasoning models that return `content=None` at `max_tokens=500`. **Mitigation:** Raise `max_tokens` (≥1500), configure explicit model + fallback list, handle empty `content`/rate-limits cleanly, and avoid `openrouter/free` during batch evaluation. |
| **Dataset Split Leakage (`val == test`)** | **High** | `whitefly_dataset/data.yaml` evaluates `val` on `test/images` and training used `val=False`. Reported `mAP50=0.9837` may overestimate generalization. **Mitigation:** Document honestly in thesis/docs and evaluate on newly collected/unseen cotton field images. |
| **Corpus Regional Mismatch (Australia/US vs Multan)** | **Medium** | Heavy Australian/US extension PDFs can surface non-local pesticide regulations or sowing windows; MNSUAM Multan policy memo (`Policy_Memo_...pdf`) yielded 0 OCR text. **Mitigation:** Include Multan/Punjab context in prompt rules, verify retrieved citations, and optionally OCR the 3 zero-text PDFs in a separate future step if approved. |
| **Local CPU Inference & Cold-Start Latency** | **Medium** | No CUDA locally (`torch 2.15.0+cpu`, 4 threads). Loading `all-MiniLM-L6-v2` + `best.pt` + ChromaDB on startup takes several seconds, and HuggingFace Hub access is needed unless the model is cached locally. **Mitigation:** Load models once in FastAPI `lifespan` (never per-request) and pre-cache `all-MiniLM-L6-v2`. |
| **Python 3.14.4 Wheel Compatibility** | **Medium** | Adding new packages (e.g., `ragas`, `pymupdf`) on Python 3.14.4 may fail if prebuilt wheels are unavailable or pull conflicting dependencies. **Mitigation:** Do not blindly upgrade `.venv`; test optional eval packages in isolation or implement lightweight LLM-as-judge / IR metrics natively if `ragas` lacks wheels. |
| **Agricultural / Pesticide Safety Liability** | **High** | Fabricated dosages or misinterpreting "whitefly detected = apply chemical X" is unsafe. **Mitigation:** Enforce strict grounding prompt ("Never invent pesticide doses"), attach detection context as supporting observation only (not disease diagnosis), and display an agricultural expert review disclaimer. |

---

## Part G — Recommended Final Architecture & Evaluation Plan

### 1. Recommended Directory Layout
The proposed layout aligns cleanly with existing assets, with minor refinements (`existing_work/*/extracted/` reserved for unmodified backup inspection copies, `models/best.pt` for active inference, `rag/vector_db_restored/` for restored ChromaDB, and `advisory_service.py` to decouple detection-aware prompting from raw RAG/LLM calls):

```text
D:\Cotton_Whitefly_FYP\
├── existing_work/
│   ├── YOLO/
│   │   ├── zip_backup/project_backup(YOLOv8n).zip   (preserved untouched)
│   │   └── extracted/                               (optional read-only reference copy)
│   └── RAG/
│       ├── zip_backup/Cotton_Whitefly_RAG_Backup.zip (preserved untouched)
│       └── extracted/                               (optional read-only reference copy)
├── models/
│   └── best.pt                                      (extracted from runs/whitefly/yolov8n-2/weights/best.pt)
├── rag/
│   ├── documents/                                   (cotton_whitefly_chunks.jsonl, document_extraction_report.csv)
│   ├── embeddings/                                  (embeddings.npy)
│   ├── metadata/                                    (ids.json, documents.json, metadatas.json, project_info.json)
│   └── vector_db_restored/                          (restored ChromaDB collection: cotton_knowledge)
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── api/endpoints/                           (health.py, detection.py, advisory.py)
│   │   ├── core/                                    (config.py, logging.py)
│   │   ├── schemas/                                 (detection.py, advisory.py)
│   │   ├── services/
│   │   │   ├── yolo_service.py
│   │   │   ├── rag_service.py
│   │   │   ├── llm_service.py
│   │   │   └── advisory_service.py
│   │   └── utils/
│   └── tests/
├── frontend/
│   ├── app.py
│   ├── components/
│   └── assets/
├── evaluation/
│   ├── yolo/
│   ├── rag/
│   └── integration/
├── results/
│   ├── detection/
│   ├── advisory/
│   └── reports/
├── documentation/
│   └── PROJECT_TECHNICAL_AUDIT.md
├── scripts/
│   └── restore_chromadb.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### 2. Planned API Endpoints & Detection-Aware Flow
1. `GET /health` — Reports model readiness (`yolo_loaded`, `embedding_model_loaded`, `chromadb_count`, `llm_configured`).
2. `POST /api/v1/detection/predict` — Accepts multipart image upload + optional `conf` threshold; returns `whitefly_count`, `detections` (`bbox_xyxy`, `confidence`, `class_name`), `inference_time_ms`, and annotated image (URL/base64).
3. `POST /api/v1/advisory` — Accepts `question`, optional `detection_summary` (from `/detection/predict`), `location` (default `"Multan, Punjab, Pakistan"`), and `top_k` (default `5`); retrieves top-k chunks from `cotton_knowledge`, injects detection evidence as non-diagnostic context into the prompt, generates grounded advice via OpenRouter, verifies citations against retrieved chunks, and returns `answer`, `citations` (`filename`, `page`, `distance`, `snippet`), and `model_used`.

### 3. Evaluation Plan
- **YOLO Evaluation (`evaluation/yolo/`):**
  - Run `best.pt` evaluation across confidence thresholds (e.g., `0.05`, `0.15`, `0.25`, `0.35`) on `whitefly_dataset/test` and, ideally, a newly collected Multan cotton field image subset (to avoid `val == test` bias).
  - Report Precision, Recall, mAP@50, mAP@50-95, confusion matrix, and CPU inference latency (ms/image).
- **RAG Evaluation (`evaluation/rag/`):**
  - First populate ground-truth `reference_answer` and `relevant_sources` for at least 15–25 Multan-relevant + general whitefly questions.
  - Measure Retrieval IR metrics: `Precision@5`, `Recall@5`, `MRR@5`, and cosine distance distribution.
  - Measure Generation metrics: Answer Correctness, Faithfulness (claim grounding against retrieved chunks), Citation Accuracy (cited `filename + page` verified present in `retrieved_sources`), Refusal Accuracy (correctly stating when context lacks information, e.g., humidity), and Hallucination Rate (especially pesticide dosages).
  - Use `ragas` **only if** Python 3.14 wheel compatibility, non-rate-limited judge LLM access, and complete `(question, contexts, answer, ground_truth)` triples are satisfied; otherwise use deterministic IR metrics + structured human/LLM-judge rubric.
- **End-to-End Integration Evaluation (`evaluation/integration/`):**
  - Test image upload -> YOLO detection -> detection-aware advisory pipeline across: (a) positive whitefly image, (b) clean leaf / 0 detections, (c) out-of-scope question, (d) corrupted image / oversized file, and (e) simulated OpenRouter 429/timeout failure.
  - Record end-to-end latency, detection-to-advisory consistency, and HTTP error handling.
