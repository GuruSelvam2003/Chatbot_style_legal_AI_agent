"""RAG pipeline: retrieval from the vector store + grounded generation."""
from app.models import Citation, QAResponse
from app.services.llm import get_llm_client
from app.services.vector_store import get_vector_store


def answer_question(question: str, top_k: int = 5) -> QAResponse:
    store = get_vector_store()
    hits = store.query(question, top_k=top_k)

    if not hits:
        return QAResponse(
            question=question,
            answer=(
                "No indexed case law matches this question yet. "
                "Search for relevant cases and ingest them first."
            ),
            citations=[],
        )

    llm = get_llm_client()
    answer = llm.answer_question(question, hits)

    citations = [
        Citation(
            doc_id=hit["doc_id"],
            title=hit["title"],
            source_url=hit.get("source_url"),
            excerpt=hit["text"][:300],
        )
        for hit in hits
    ]

    return QAResponse(question=question, answer=answer, citations=citations)
