from fastapi import APIRouter, HTTPException

from app.models import IngestRequest, IngestResponse
from app.services.kanoon_client import KanoonClient
from app.services.vector_store import chunk_text, get_vector_store

router = APIRouter(tags=["ingest"])


@router.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest):
    store = get_vector_store()

    if store.is_indexed(request.doc_id):
        client = KanoonClient()
        try:
            doc = client.get_document(request.doc_id)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to fetch document: {exc}")
        return IngestResponse(
            doc_id=request.doc_id,
            title=doc["title"],
            chunks_indexed=0,
            already_indexed=True,
        )

    client = KanoonClient()
    try:
        doc = client.get_document(request.doc_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch document: {exc}")

    if not doc.get("text"):
        raise HTTPException(status_code=404, detail="Document text not found")

    chunks = chunk_text(doc["text"])
    chunks_indexed = store.add_document(
        doc_id=request.doc_id,
        title=doc["title"],
        source_url=doc["source_url"],
        chunks=chunks,
    )

    return IngestResponse(
        doc_id=request.doc_id,
        title=doc["title"],
        chunks_indexed=chunks_indexed,
    )
