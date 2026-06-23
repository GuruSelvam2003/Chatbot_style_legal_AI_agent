from fastapi import APIRouter, HTTPException

from app.models import SummarizeRequest, SummarizeResponse
from app.services.kanoon_client import KanoonClient
from app.services.llm import get_llm_client

router = APIRouter(tags=["summarize"])


@router.post("/summarize", response_model=SummarizeResponse)
def summarize(request: SummarizeRequest):
    client = KanoonClient()
    try:
        doc = client.get_document(request.doc_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch document: {exc}")

    if not doc.get("text"):
        raise HTTPException(status_code=404, detail="Document text not found")

    llm = get_llm_client()
    try:
        summary = llm.summarize(doc["title"], doc["text"])
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    return SummarizeResponse(doc_id=request.doc_id, title=doc["title"], summary=summary)
