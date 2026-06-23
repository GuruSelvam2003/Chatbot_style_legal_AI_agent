from fastapi import APIRouter, HTTPException, Query

from app.models import SearchResponse
from app.services.kanoon_client import KanoonClient

router = APIRouter(tags=["search"])


@router.get("/search", response_model=SearchResponse)
def search(q: str = Query(..., min_length=1), page: int = 0):
    client = KanoonClient()
    try:
        results = client.search(q, page=page)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Search failed: {exc}")

    return SearchResponse(query=q, results=results)
