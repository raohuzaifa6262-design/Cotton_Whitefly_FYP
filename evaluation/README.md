# Evaluation Framework (`evaluation/`)

This directory contains reproducible evaluation scripts for the **Cotton Whitefly Detection and AI-Based Agricultural Advisory System** without retraining YOLOv8n, regenerating embeddings, or making paid OpenRouter API calls.

---

## 1. YOLO Evaluation (`evaluation/yolo/`)

### How to Run
```powershell
cd D:\Cotton_Whitefly_FYP
D:\Cotton_Whitefly_FYP\.venv\Scripts\python.exe evaluation/yolo/evaluate_yolo.py
```

### What It Does
- Safely extracts `whitefly_dataset/` from `existing_work/YOLO/zip_backup/project_backup(YOLOv8n).zip` into `existing_work/YOLO/extracted/whitefly_dataset/` (if not already present).
- Loads the trained single-class checkpoint `models/best.pt` (`nc=1`, `whitefly`) and runs Ultralytics validation on `test/images` (142 images) on CPU.
- Compares local CPU validation metrics against the Colab Epoch-50 `results.csv` reference.

### Output Files
- `evaluation/yolo/yolo_metrics.json`
- `evaluation/yolo/yolo_metrics.csv`
- `evaluation/yolo/val_run/` (confusion matrix, PR/F1 curves)

### Metric Definitions
- **Precision:** Fraction of predicted whitefly bounding boxes that match ground truth (`TP / (TP + FP)`).
- **Recall:** Fraction of actual ground-truth whiteflies detected (`TP / (TP + FN)`).
- **mAP@50:** Mean Average Precision at IoU threshold `0.50`.
- **mAP@50-95:** Mean Average Precision averaged across IoU thresholds `0.50` to `0.95` (step `0.05`).

> **Dataset Limitation:** In the original Roboflow/Colab `data.yaml`, both `val` and `test` point to `test/images` (142 images). There is no separate held-out validation split.

---

## 2. RAG Evaluation (`evaluation/rag/`)

### How to Run
```powershell
cd D:\Cotton_Whitefly_FYP
D:\Cotton_Whitefly_FYP\.venv\Scripts\python.exe evaluation/rag/evaluate_rag.py
```

### What It Does
- Audits the previous 15-question Colab evaluation (`rag/documents/cotton_rag_evaluation_results.csv`).
- Queries the restored local ChromaDB collection (`cotton_knowledge`, 7,286 vectors) with `top_k=5` across all 15 questions and compares retrieved source order against the historical backup.
- Computes `Precision@5`, `Recall@5`, and `MRR@5` **only** for questions that have human-annotated `relevant_sources` in `evaluation/rag/ground_truth_annotations.csv`.

### Adding Manual Ground-Truth Annotations
Open `evaluation/rag/ground_truth_annotations.csv` and populate:
- `relevant_sources`: semicolon-separated PDF filenames (e.g., `SLW booklet - May 2018.pdf; pnwhiteflies.pdf`).
- `reference_answer`: expert-verified answer text.

Then re-run `evaluate_rag.py` to compute IR metrics.

### Metric Definitions
- **Cosine Distance / Similarity:** `1 - cosine_similarity` returned by ChromaDB on L2-normalized `all-MiniLM-L6-v2` vectors (lower distance = higher semantic match).
- **Precision@5:** Fraction of the top 5 retrieved documents that appear in `relevant_sources`.
- **Recall@5:** Fraction of `relevant_sources` captured within the top 5 retrieved documents.
- **MRR@5 (Mean Reciprocal Rank):** `1 / rank` of the first relevant document in the top 5 (`0` if none).
- **Pending Live LLM Metrics:** Faithfulness, Answer Correctness, and Citation Accuracy require live LLM generation plus manual reference answers.

---

## 3. Integration Evaluation (`evaluation/integration/`)

### How to Run
```powershell
cd D:\Cotton_Whitefly_FYP
D:\Cotton_Whitefly_FYP\.venv\Scripts\python.exe evaluation/integration/evaluate_integration.py
```

### What It Does
- Benchmarks local CPU YOLOv8n detection latency across 10 labeled test images.
- Benchmarks local ChromaDB retrieval latency across 5 agricultural queries.
- Verifies invalid image (`400`), missing API key (`503`), and detection-to-advisory consistency (`mocked LLM` + real ChromaDB retrieval).
- Saves `evaluation/integration/integration_metrics.csv` and `evaluation/integration/integration_summary.json`.
