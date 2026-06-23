from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.routers import chat, ingest, predict, qa, search, summarize

app = FastAPI(
    title="Legal AI Agent - Indian Case Law",
    description="RAG-based research assistant for Indian case law.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(search.router)
app.include_router(ingest.router)
app.include_router(qa.router)
app.include_router(summarize.router)
app.include_router(predict.router)
app.include_router(chat.router)


@app.get("/health")
def health():
    return {"status": "ok"}


app.mount("/ui", StaticFiles(directory="static", html=True), name="ui")
