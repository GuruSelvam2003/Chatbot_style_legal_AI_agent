from typing import Optional
from pydantic import BaseModel


class SearchResult(BaseModel):
    doc_id: str
    title: str
    court: Optional[str] = None
    date: Optional[str] = None
    snippet: Optional[str] = None
    source_url: Optional[str] = None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


class IngestRequest(BaseModel):
    doc_id: str


class IngestResponse(BaseModel):
    doc_id: str
    title: str
    chunks_indexed: int
    already_indexed: bool = False


class QARequest(BaseModel):
    question: str
    top_k: int = 5


class Citation(BaseModel):
    doc_id: str
    title: str
    source_url: Optional[str] = None
    excerpt: str


class QAResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]


class SummarizeRequest(BaseModel):
    doc_id: str


class SummarizeResponse(BaseModel):
    doc_id: str
    title: str
    summary: str


# ── Phase 2: Outcome prediction ──────────────────────────────────────────────

OUTCOME_LABELS = ["ALLOWED", "DISMISSED", "REMANDED", "MODIFIED", "UNKNOWN"]


class LabelRequest(BaseModel):
    doc_id: str


class LabelResponse(BaseModel):
    doc_id: str
    title: str
    outcome: str          # one of OUTCOME_LABELS
    rationale: str        # one-sentence reason extracted from the judgment
    already_labeled: bool = False


class PredictRequest(BaseModel):
    facts: str            # brief description of the case / legal question
    top_k: int = 7       # number of similar cases to retrieve


class SimilarCase(BaseModel):
    doc_id: str
    title: str
    source_url: Optional[str] = None
    outcome: str
    rationale: str
    similarity_rank: int


class PredictResponse(BaseModel):
    facts: str
    predicted_outcome: str
    confidence: float          # fraction of top_k that agree
    explanation: str           # LLM-generated explanation
    similar_cases: list[SimilarCase]


# ── Phase 3: Chat / Conversation ─────────────────────────────────────────────

class Message(BaseModel):
    id: str                         # server-generated UUID
    role: str                       # "user" | "assistant"
    content: str
    citations: list[Citation] = []  # populated on assistant messages
    created_at: str                 # ISO-8601 UTC string


class Conversation(BaseModel):
    id: str
    title: str                      # first 60 chars of first user message
    created_at: str
    updated_at: str
    messages: list[Message] = []


class ConversationSummary(BaseModel):
    id: str
    title: str
    preview: str                    # last message content, truncated to 120 chars
    message_count: int
    created_at: str
    updated_at: str


class ChatRequest(BaseModel):
    message: str
    top_k: int = 5


class ChatResponse(BaseModel):
    conversation_id: str
    message: Message                # the assistant reply
