# Cotton Whitefly Detection and AI-Based Agricultural Advisory System — FYP Evaluation Summary

**Target District:** Multan, Punjab, Pakistan  
**Audit & Verification Date:** 2026-12-09  
**Verified Artifact Sources:** `evaluation/yolo/yolo_metrics.{json,csv}`, `evaluation/rag/{rag_evaluation_summary.json,rag_retrieval_evaluation.csv}`, `evaluation/integration/integration_{summary.json,metrics.csv}`

---

## 1. Presentation-Ready Summary of Measured Results

| Component | Metric | Measured Result | Scope / Evaluation Condition | Key Technical Limitation |
| :--- | :--- | :---: | :--- | :--- |
| **YOLOv8n (`models/best.pt`)** | **Evaluated Images** | `142` (`25` background) | `whitefly_dataset/test/images`, `nc=1` (`whitefly`), `imgsz=640`, CPU | `val` and `test` point to the exact same 142-image split (`data.yaml`); no unseen validation set |
| **YOLOv8n (`models/best.pt`)** | **Precision** | `0.94820` | Ultralytics `model.val()` local CPU (Colab Ep. 50 ref: `0.94812`) | Training used `val=False` for epochs 1–49 (metrics computed only at Ep. 50) |
| **YOLOv8n (`models/best.pt`)** | **Recall** | `0.99367` | Ultralytics `model.val()` local CPU (Colab Ep. 50 ref: `0.99367`) | Same dataset split caveat; Roboflow images differ from Multan smartphone field photos |
| **YOLOv8n (`models/best.pt`)** | **mAP@50** | `0.98369` | Ultralytics `model.val()` local CPU (Colab Ep. 50 ref: `0.98370`) | Single-class `whitefly` only (does not diagnose CLCuV or other diseases) |
| **YOLOv8n (`models/best.pt`)** | **mAP@50-95** | `0.68706` | Ultralytics `model.val()` local CPU (Colab Ep. 50 ref: `0.68713`) | Tight IoU localization lower than mAP@50 due to small pest scale |
| **YOLOv8n (`models/best.pt`)** | **CPU Model Inference Speed** | `96.803 ms/img` | Ultralytics `model.val()` pure model inference (`+2.841 ms` pre, `+1.037 ms` post) | Excludes HTTP upload, PIL decoding, and API JSON serialization overhead |
| **RAG (`cotton_knowledge`)** | **Restored Vectors** | `7,286` (`384-D`) | `all-MiniLM-L6-v2`, `float32`, L2-normalized, cosine space | Original `chroma_cotton_db` absent from backup; restored from `chroma_export/` |
| **RAG (`cotton_knowledge`)** | **Retrieval Reproducibility** | `15 / 15` exact matches | Top-5 source & order comparison vs. Colab `cotton_rag_evaluation_results.csv` | **Reproducibility only — NOT retrieval relevance** (`Precision@5`/`Recall@5`/`MRR@5` unmeasured) |
| **RAG (`cotton_knowledge`)** | **Mean Retrieval Latency** | `20.71 ms` | 15 evaluation queries (`min 16.14 ms`, `max 34.66 ms`) | Standalone `RAGService.retrieve()` without HTTP overhead |
| **RAG (`cotton_knowledge`)** | **Mean Top-5 Cosine Distance** | `0.3298` | Across all 15 queries (`top_k=5`) | Q13 (humidity) had weakest match (`0.4365` top-1) despite 79 corpus chunks containing `"humidity"` |
| **Integration (FastAPI)** | **Integration Suite Pass Rate** | `19 / 19` (`100%`) | `TestClient` against real YOLO + real ChromaDB + mocked LLM consistency | Live OpenRouter LLM generation **not tested** (`OPENROUTER_API_KEY` not configured) |
| **Integration (FastAPI)** | **API Detection Latency** | `185.24 ms` mean | 10 labeled test images via `POST /api/v1/detection/predict` (`min 147.05`, `p95/max 313.69 ms`) | End-to-end HTTP request time (distinct from `96.803 ms` raw model inference) |
| **Integration (FastAPI)** | **API Retrieval Latency** | `28.54 ms` mean | 5 queries inside integration suite (`min 24.80`, `max 36.59 ms`) | Local ChromaDB CPU query latency |
| **System Tests (`pytest`)** | **Automated Test Suite** | `17 / 17` passed | 10 backend tests + 7 frontend/live-Uvicorn/`AppTest` checks (`0` failed, `0` skipped) | 2 advisory tests use mocked LLM; OpenRouter `503`/`502` error guards tested locally |

---

## 2. Historical 15-Question RAG Failure & Humidity-Query Audit

| Aspect | Observed Evidence | Root Cause |
| :--- | :--- | :--- |
| **12 Historical `"Failed"` Answers** | All 12 rows retrieved 5 PDF sources (`retrieved_sources` populated), but `answer` was empty/`None`. | `MODEL_NAME="openrouter/free"` routed to reasoning models whose `reasoning_tokens` exhausted `max_tokens=500` before emitting `message.content`, combined with OpenRouter's `429` free-tier limit (50 req/day). |
| **1 Historical False-Positive `"Success"` (Q13: Humidity)** | Q13 (*"How does humidity affect whitefly populations?"*) was marked `"Success"`, yet the LLM answered *"The provided context does not contain information on how humidity affects whitefly populations."* | Evaluation script labeled any non-empty string as `"Success"`. Locally measured cosine distance shows Q13 had the weakest top-5 match (`top_1=0.4365`, `mean=0.4433`), even though `"humidity"` appears in `79` corpus chunks (`"relative humidity"` in `41`) — a dense-retrieval ranking limitation. |
| **Remaining 2 Historical `"Success"` Answers** | Q4 (plant damage) and Q8 (biological control) produced grounded cited answers. | Non-reasoning/within-budget completion succeeded before quota exhaustion. |

---

## 3. Explicitly Pending Evaluations (Not Yet Measured)

| Pending Evaluation | Current Status | Requirement to Complete |
| :--- | :---: | :--- |
| **RAG Relevance Metrics (`Precision@5`, `Recall@5`, `MRR@5`)** | `null` (`0 / 15` annotated) | Domain expert / student annotation of `relevant_sources` and `reference_answer` in `evaluation/rag/ground_truth_annotations.csv`. |
| **Live OpenRouter Generation & RAGAS (`Faithfulness`, `Correctness`, `Citation Accuracy`)** | Not tested (`live_llm_tested=false`) | Active `OPENROUTER_API_KEY` in `.env` with non-exhausted quota + manual reference answers. |
| **Independent Field-Image Generalization** | Not tested | Collect and label real cotton leaf smartphone photos from Multan cotton fields (independent of Roboflow `test/images`). |

---

## 4. Presentation-Ready Key Limitations to Disclose
1. **No Independent YOLO Validation Split:** `val` and `test` both reference the same 142 Roboflow images (`val == test`), and Colab training ran with `val=False` for epochs 1–49.
2. **Single-Class Visual Scope:** YOLOv8n detects `whitefly` only; it does not classify leaf curl virus (CLCuV), nutrient stress, or life stages.
3. **Dense Retrieval vs. Keyword Misses:** Pure dense embeddings (`all-MiniLM-L6-v2`) missed exact humidity chunks at `top_k=5` despite 79 matching chunks in the corpus.
4. **Corpus Geography Mix:** Top retrieved guides include Australian/US cotton extension manuals alongside Multan/Punjab research papers; prompt-level regional framing and agronomist verification remain necessary.
5. **Unverified Live OpenRouter Output:** Live generation awaits an active/funded `OPENROUTER_API_KEY` in `.env`.
