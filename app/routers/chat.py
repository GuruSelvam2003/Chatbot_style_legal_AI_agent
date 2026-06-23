"""Phase 3: Multi-turn chat with RAG and server-side conversation storage."""
from fastapi import APIRouter, HTTPException

from app.models import (
    ChatRequest,
    ChatResponse,
    Citation,
    Conversation,
    ConversationSummary,
    Message,
)
from app.services import conversation_store
from app.services.llm import get_llm_client
from app.services.vector_store import get_vector_store

router = APIRouter(prefix="/conversations", tags=["chat"])

# Maximum prior turns included in LLM history (each turn = 1 user + 1 assistant msg)
_MAX_HISTORY_TURNS = 3


@router.get("", response_model=list[ConversationSummary])
def list_conversations():
    """Return all conversations sorted newest-first."""
    return conversation_store.list_conversations()


@router.post("", response_model=Conversation, status_code=201)
def create_conversation():
    """Create a new empty conversation."""
    return conversation_store.create_conversation()


@router.get("/{conv_id}", response_model=Conversation)
def get_conversation(conv_id: str):
    conv = conversation_store.get_conversation(conv_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@router.delete("/{conv_id}", status_code=204)
def delete_conversation(conv_id: str):
    deleted = conversation_store.delete_conversation(conv_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")


@router.post("/{conv_id}/chat", response_model=ChatResponse)
def chat(conv_id: str, request: ChatRequest):
    """
    Main chat endpoint.
    1. Validates conversation exists.
    2. Persists the user message.
    3. Retrieves RAG context from ChromaDB.
    4. Builds history slice from stored messages.
    5. Calls LLM with context + history.
    6. Persists assistant reply with citations.
    7. Returns ChatResponse.
    """
    # 1. Validate
    if conversation_store.get_conversation(conv_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    # 2. Persist user message
    try:
        conversation_store.add_message(conv_id=conv_id, role="user", content=request.message)
    except KeyError:
        raise HTTPException(status_code=404, detail="Conversation not found")

    # 3. RAG retrieval
    store = get_vector_store()
    hits = store.query(request.message, top_k=request.top_k)

    citations: list[dict] = []

    if not hits:
        answer_text = (
            "No indexed case law matches this question yet. "
            "Use the Search tool in the sidebar to find cases and ingest them first."
        )
    else:
        # 4. Build history from prior messages (exclude the user msg we just added)
        conv = conversation_store.get_conversation(conv_id)
        prior_msgs = conv["messages"][:-1]  # all except the just-added user message
        history_slice = prior_msgs[-(_MAX_HISTORY_TURNS * 2):]
        history = [{"role": m["role"], "content": m["content"]} for m in history_slice]

        # 5. LLM call
        llm = get_llm_client()
        try:
            answer_text = llm.answer_question(
                question=request.message,
                context_chunks=hits,
                history=history if history else None,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

        # 6a. Build citations list
        citations = [
            {
                "doc_id": hit["doc_id"],
                "title": hit["title"],
                "source_url": hit.get("source_url"),
                "excerpt": hit["text"][:300],
            }
            for hit in hits
        ]

    # 6b. Persist assistant message
    try:
        assistant_msg_dict = conversation_store.add_message(
            conv_id=conv_id,
            role="assistant",
            content=answer_text,
            citations=citations,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Conversation not found")

    # 7. Return response
    assistant_msg = Message(
        id=assistant_msg_dict["id"],
        role="assistant",
        content=answer_text,
        citations=[Citation(**c) for c in citations],
        created_at=assistant_msg_dict["created_at"],
    )
    return ChatResponse(conversation_id=conv_id, message=assistant_msg)
