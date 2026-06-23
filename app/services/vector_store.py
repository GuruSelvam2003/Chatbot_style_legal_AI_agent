"""Embedding + ChromaDB persistent vector store for case law chunks."""
import chromadb
from chromadb.utils import embedding_functions

from app.config import settings

COLLECTION_NAME = "case_law"


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=settings.chroma_dir)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model,
            model_kwargs={"use_safetensors": False},
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME, embedding_function=self.embedding_fn
        )

    def is_indexed(self, doc_id: str) -> bool:
        existing = self.collection.get(where={"doc_id": doc_id}, limit=1)
        return len(existing.get("ids", [])) > 0

    def add_document(
        self, doc_id: str, title: str, source_url: str, chunks: list[str]
    ) -> int:
        if not chunks:
            return 0

        ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
        metadatas = [
            {"doc_id": doc_id, "title": title, "source_url": source_url, "chunk_index": i}
            for i in range(len(chunks))
        ]
        self.collection.add(ids=ids, documents=chunks, metadatas=metadatas)
        return len(chunks)

    def query(self, question: str, top_k: int = 5) -> list[dict]:
        results = self.collection.query(query_texts=[question], n_results=top_k)

        hits = []
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        for doc, meta in zip(documents, metadatas):
            hits.append({"text": doc, **meta})
        return hits


_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Simple character-based chunking with overlap, splitting on whitespace."""
    text = " ".join(text.split())
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    return chunks
