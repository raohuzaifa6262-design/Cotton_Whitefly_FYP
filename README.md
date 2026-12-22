# Cotton Whitefly Detection and AI-Based Agricultural Advisory System

Final Year Project (BS Data Science) prototype for cotton whitefly detection and evidence-grounded agricultural advisory focused on **Multan, Punjab, Pakistan**. The system combines a **YOLOv8n** object detector (`whitefly`), a restored **ChromaDB** agricultural knowledge base (`cotton_knowledge`, 7,286 chunks embedded with `sentence-transformers/all-MiniLM-L6-v2`), and **OpenRouter** LLM synthesis behind a **FastAPI** backend and **Streamlit** frontend.

> **Scope & Safety Notice:** Uploaded images provide supporting visual evidence of whitefly presence only. Disease diagnosis (e.g., Cotton Leaf Curl Virus) is not implemented. Agricultural recommendations should be verified by a qualified local agronomist before field application.

---

## Current Project Status

- **Restored & Validated:**
  - `models/best.pt` (YOLOv8n single-class `whitefly` detector)
  - `rag/vector_db_restored/` (ChromaDB `cotton_knowledge` with 7,286 precomputed 384-D vectors)
  - FastAPI backend (`GET /health`, `POST /api/v1/detection/predict`, `POST /api/v1/advisory`, Swagger `/docs`)
  - Streamlit frontend (`Home / Dashboard`, `Whitefly Image Detection`, `Agricultural Advisory`)
- **Pending Live Verification:**
  - Live OpenRouter LLM generation requires a valid `OPENROUTER_API_KEY` in `.env`. When unconfigured or unavailable, the frontend honestly reports that live AI generation is unavailable without fabricating answers.
- **Preserved Untouched:** Original ZIP backups under `existing_work/YOLO/zip_backup/` and `existing_work/RAG/zip_backup/`.

---

## Directory Structure

```text
Cotton_Whitefly_FYP/
├── backend/                  # FastAPI application, services, schemas, and tests
├── frontend/                 # Streamlit dashboard, API client, theme, and tests
│   ├── app.py
│   ├── api_client.py
│   ├── config.py
│   ├── requirements.txt
│   └── components/
├── models/best.pt            # Extracted YOLOv8n checkpoint (1 class: whitefly)
├── rag/                      # Extracted vectors, metadata, documents, vector_db_restored/
├── existing_work/            # Preserved original YOLO and RAG ZIP backups
├── evaluation/               # YOLO, RAG, and integration evaluation directories
├── results/                  # Detection and advisory outputs
├── documentation/            # Technical audit and backend validation report
├── scripts/restore_assets.py # Asset extraction and ChromaDB restoration script
├── requirements.txt          # Root Python dependencies
└── .env.example              # Environment configuration template
```

---

## Environment Configuration

1. Copy `.env.example` to `.env` in `D:\Cotton_Whitefly_FYP\`:

```powershell
Copy-Item .env.example .env
```

2. Edit `.env` privately (excluded by `.gitignore`) and set your OpenRouter API key and backend URL:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=openrouter/free
BACKEND_API_URL=http://127.0.0.1:8000
```

---

## Running the Application (Backend & Frontend Separately)

Activate or invoke the existing virtual environment at `D:\Cotton_Whitefly_FYP\.venv`.

### 1. Start the FastAPI Backend (Terminal 1)

```powershell
cd D:\Cotton_Whitefly_FYP
D:\Cotton_Whitefly_FYP\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Health check: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`

### 2. Start the Streamlit Frontend (Terminal 2)

```powershell
cd D:\Cotton_Whitefly_FYP
$env:BACKEND_API_URL="http://127.0.0.1:8000"
D:\Cotton_Whitefly_FYP\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501
```

- Dashboard URL: `http://localhost:8501`

*(Optional standalone frontend install if deploying separately: `pip install -r frontend/requirements.txt`.)*

---

## Running Automated Tests

```powershell
cd D:\Cotton_Whitefly_FYP
D:\Cotton_Whitefly_FYP\.venv\Scripts\python.exe -m pytest -v
```
