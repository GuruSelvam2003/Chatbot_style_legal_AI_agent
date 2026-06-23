"""Phase 2: Case outcome prediction via kNN over ChromaDB embeddings."""
from collections import Counter

from app.models import PredictResponse, SimilarCase
from app.services.llm import get_llm_client
from app.services.outcome_store import get_all_labels
from app.services.vector_store import get_vector_store


def predict_outcome(facts: str, top_k: int = 7) -> PredictResponse:
    store = get_vector_store()
    labels = get_all_labels()

    if not labels:
        return PredictResponse(
            facts=facts,
            predicted_outcome="UNKNOWN",
            confidence=0.0,
            explanation=(
                "No labeled cases in the store yet. "
                "Use the 'Label' button on ingested cases first."
            ),
            similar_cases=[],
        )

    # Retrieve more candidates than top_k so we can filter to labeled ones.
    hits = store.query(facts, top_k=top_k * 3)

    # Keep only hits that have been labeled, deduplicate by doc_id.
    seen = set()
    labeled_hits = []
    for h in hits:
        doc_id = h["doc_id"]
        if doc_id in labels and doc_id not in seen:
            seen.add(doc_id)
            entry = labels[doc_id]
            labeled_hits.append({**h, **entry})
        if len(labeled_hits) >= top_k:
            break

    if not labeled_hits:
        return PredictResponse(
            facts=facts,
            predicted_outcome="UNKNOWN",
            confidence=0.0,
            explanation=(
                "The retrieved similar cases have not been labeled yet. "
                "Ingest some cases and label them first."
            ),
            similar_cases=[],
        )

    # Majority-vote over outcome labels
    outcome_counts = Counter(h["outcome"] for h in labeled_hits)
    predicted_outcome, top_count = outcome_counts.most_common(1)[0]
    confidence = round(top_count / len(labeled_hits), 2)

    similar_cases = [
        SimilarCase(
            doc_id=h["doc_id"],
            title=h["title"],
            source_url=h.get("source_url"),
            outcome=h["outcome"],
            rationale=h["rationale"],
            similarity_rank=i + 1,
        )
        for i, h in enumerate(labeled_hits)
    ]

    llm = get_llm_client()
    try:
        explanation = llm.explain_prediction(
            facts=facts,
            predicted_outcome=predicted_outcome,
            similar_cases=[
                {"title": h["title"], "outcome": h["outcome"], "rationale": h["rationale"]}
                for h in labeled_hits
            ],
        )
    except RuntimeError as exc:
        explanation = f"(LLM unavailable: {exc})"

    return PredictResponse(
        facts=facts,
        predicted_outcome=predicted_outcome,
        confidence=confidence,
        explanation=explanation,
        similar_cases=similar_cases,
    )
