# Private Local RAG Chatbot (Qwen 0.5B & Qdrant)

A 100% private, local knowledge-based AI chatbot built using Retrieval-Augmented Generation (RAG). It allows you to feed custom training data (PDFs, CSVs, TXT, MD) and query it directly using the lightweight **Qwen-2.5-0.5B-Instruct** model running entirely on your machine.

No external model APIs or paid keys are used. All models are cached and executed locally.

---

## 🏗️ Architecture

```
                  ┌─────────────────┐
                  │  Vite React UI  │
                  └────────┬────────┘
                           │ API Requests
                           ▼
                  ┌─────────────────┐
                  │ FastAPI Backend │
                  └────────┬────────┘
                           │
       ┌───────────────────┼───────────────────┐
       ▼                   ▼                   ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  MongoDB     │    │  Redis       │    │  Qdrant      │
│  (History)   │    │  (Cache)     │    │  (Vector DB) │
└──────────────┘    └──────────────┘    └──────────────┘
```

- **Frontend**: Vite + React + TypeScript with styled Vanilla CSS. Includes a clean sidebar, conversation list, and interactive source document tracker.
- **Backend**: FastAPI (Python) exposing streaming routes, multipart document parsing, and metadata collection.
- **Vector DB**: Qdrant running locally to index document chunk vectors.
- **Embedding Model**: `BAAI/bge-small-en-v1.5` (384-dim, loaded locally via Sentence-Transformers).
- **LLM Model**: `Qwen/Qwen2.5-0.5B-Instruct` (loaded locally via HuggingFace Transformers, with SSE streaming).
- **Metadata/History**: MongoDB for chats, logs, and document statuses.
- **Cache/Health**: Redis for general memory cache/connectivity.

---

## ⚡ Quick Start with Docker Compose

Ensure you have **Docker** and **Docker Compose** installed.

### 1. Initialize Configuration
Make sure a `.env` exists in the root folder (preconfigured values will read from it):
```bash
cp .env.example .env
```

### 2. Run All Services
Spin up MongoDB, Redis, Qdrant, backend API, and React frontend:
```bash
docker-compose up --build
```
> [!NOTE]
> The first startup will take longer because the backend has to download the **Qwen-2.5-0.5B-Instruct** model (~940MB) and the **BGE Embedding** model (~130MB).
> These models are saved to the `hf_cache` Docker volume and will load instantly on subsequent starts.

### 3. Open the UI
- **React UI**: [http://localhost:5173](http://localhost:5173)
- **FastAPI Documentation**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Qdrant Dashboard**: [http://localhost:6333/dashboard](http://localhost:6333/dashboard)

---

## 🛠️ Local Development (Alternative Setup)

If you wish to run the backend and frontend services locally (outside of Docker) while leaving the databases in Docker:

### 1. Run Databases in Docker
Comment out the `backend` and `frontend` services in `docker-compose.yml`, then start the storage layers:
```bash
docker-compose up -d mongodb redis qdrant
```

### 2. Run Backend Locally
Navigate to `/backend`:
```bash
cd backend
# Create and activate python virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies (CPU-optimized PyTorch will download)
pip install -r requirements.txt

# Start backend dev server
uvicorn main:app --reload --port 8000
```

### 3. Run Frontend Locally
Navigate to `/frontend` in a new terminal:
```bash
cd frontend
# Install node packages
npm install

# Start Vite server
npm run dev
```

---

## 📂 Custom Knowledge Feed (How it works)

1. Go to the **Knowledge Base** tab in the UI.
2. Drag and drop or select a file (PDF, CSV, TXT, MD, LOG).
3. The backend does the following:
   - **Extracts text**: Custom parsers process standard text files, extract lines from PDFs, and represent tabular CSV rows in string representations (e.g., `Header: value`).
   - **Split text**: Splits text into 600-character chunks with a 120-character overlap.
   - **Vectorize**: Embeds text using local `bge-small-en-v1.5`.
   - **Index**: Saves the resulting vectors into Qdrant collection `knowledge_base` tagged with `document_id`.
   - **Log**: Writes metadata (upload time, chunk count) into MongoDB.
4. Switch to the **Chat Assistant** and ask a question. The system queries Qdrant for matching contexts, builds a strict system prompt instructing Qwen to stick to the facts, and streams the reply token-by-token.
