from fastapi import APIRouter, HTTPException

from app.models import LabelRequest, LabelResponse, PredictRequest, PredictResponse
from app.services import outcome_store
from app.services.kanoon_client import KanoonClient
from app.services.llm import get_llm_client
from app.services.predictor import predict_outcome

router = APIRouter(tags=["predict"])


@router.post("/label", response_model=LabelResponse)
def label(request: LabelRequest):
    """Extract and store the outcome label for an existing document."""
    existing = outcome_store.get_label(request.doc_id)
    if existing:
        return LabelResponse(
            doc_id=request.doc_id,
            title=existing["title"],
            outcome=existing["outcome"],
            rationale=existing["rationale"],
            already_labeled=True,
        )

    client = KanoonClient()
    try:
        doc = client.get_document(request.doc_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch document: {exc}")

    if not doc.get("text"):
        raise HTTPException(status_code=404, detail="Document text not found")

    llm = get_llm_client()
    try:
        result = llm.extract_outcome(doc["title"], doc["text"])
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    outcome_store.set_label(
        doc_id=request.doc_id,
        title=doc["title"],
        source_url=doc["source_url"],
        outcome=result["outcome"],
        rationale=result["rationale"],
    )

    return LabelResponse(
        doc_id=request.doc_id,
        title=doc["title"],
        outcome=result["outcome"],
        rationale=result["rationale"],
    )


@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """Predict the likely outcome for new case facts using kNN over labeled cases."""
    try:
        return predict_outcome(request.facts, top_k=request.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
