# Legal AI Agent — Indian Case Law

RAG-based research assistant for Indian case law. Supports semantic search, question answering, case summarization, outcome prediction, and multi-turn chat — all grounded in cases from [Indian Kanoon](https://indiankanoon.org).

## Stack

- **Backend:** FastAPI + Uvicorn
- **LLM:** Groq (`llama-3.1-8b-instant`)
- **Vector DB:** ChromaDB with `sentence-transformers/all-MiniLM-L6-v2` embeddings
- **Data source:** Indian Kanoon (API or HTML scraping fallback)

## Setup

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows
.\.venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env   # Windows: copy .env.example .env
# Edit .env and set GROQ_API_KEY (https://console.groq.com/keys)
```

## Run

```bash
uvicorn app.main:app --reload
```

- API docs: http://127.0.0.1:8000/docs
- Web UI: http://127.0.0.1:8000/ui

## API Endpoints

### Search & Ingestion

| Method | Path | Body | Description |
|--------|------|------|-------------|
| `GET` | `/search?q=...` | — | Search Indian Kanoon for cases |
| `POST` | `/ingest` | `{"doc_id": "..."}` | Fetch a case and index it into ChromaDB |

### Question Answering & Summarization

| Method | Path | Body | Description |
|--------|------|------|-------------|
| `POST` | `/qa` | `{"question": "...", "top_k": 5}` | Answer a question using indexed cases (RAG) |
| `POST` | `/summarize` | `{"doc_id": "..."}` | Summarize a judgment (fetched fresh, no prior indexing needed) |

### Outcome Prediction

| Method | Path | Body | Description |
|--------|------|------|-------------|
| `POST` | `/label` | `{"doc_id": "..."}` | Extract and store outcome label for an indexed case |
| `POST` | `/predict` | `{"facts": "...", "top_k": 7}` | Predict outcome from case facts using kNN over labeled cases |

### Conversations

| Method | Path | Body | Description |
|--------|------|------|-------------|
| `GET` | `/conversations` | — | List all conversations |
| `POST` | `/conversations` | — | Create a new conversation |
| `GET` | `/conversations/{id}` | — | Get conversation with full message history |
| `DELETE` | `/conversations/{id}` | — | Delete a conversation |
| `POST` | `/conversations/{id}/chat` | `{"message": "...", "top_k": 5}` | Send a message (RAG-grounded reply) |

### Utility

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |

## Notes

- Without `INDIANKANOON_API_KEY`, search and ingest fall back to scraping `indiankanoon.org` public HTML. This is best-effort and may break if the site changes.
- ChromaDB data and runtime JSON stores persist under `./data/` (gitignored).
- Outcome prediction uses majority-vote kNN over labeled cases in the vector store.
