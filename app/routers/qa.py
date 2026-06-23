from fastapi import APIRouter, HTTPException

from app.models import QARequest, QAResponse
from app.services.rag import answer_question

router = APIRouter(tags=["qa"])


@router.post("/qa", response_model=QAResponse)
def qa(request: QARequest):
    try:
        return answer_question(request.question, top_k=request.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
