"""JSON-backed store for chat conversations.

Schema of data/conversations.json:
{
  "<conv_id>": {
    "id": str,
    "title": str,
    "created_at": str,   # ISO-8601 UTC
    "updated_at": str,
    "messages": [
      {
        "id": str,
        "role": "user" | "assistant",
        "content": str,
        "citations": [...],
        "created_at": str
      }
    ]
  }
}
"""
import json
import os
import uuid
from datetime import datetime, timezone
from threading import Lock

_STORE_PATH = os.path.join("data", "conversations.json")
_lock = Lock()


# ── Private helpers ────────────────────────────────────────────────────────────

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load() -> dict:
    if not os.path.exists(_STORE_PATH):
        return {}
    with open(_STORE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(data: dict) -> None:
    os.makedirs("data", exist_ok=True)
    with open(_STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ── Public API ─────────────────────────────────────────────────────────────────

def create_conversation() -> dict:
    """Create a new empty conversation and persist it. Returns the full dict."""
    with _lock:
        data = _load()
        now = _now_iso()
        conv_id = str(uuid.uuid4())
        conv = {
            "id": conv_id,
            "title": "New Chat",
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }
        data[conv_id] = conv
        _save(data)
        return conv


def get_conversation(conv_id: str) -> dict | None:
    """Return the full conversation dict, or None if not found."""
    with _lock:
        return _load().get(conv_id)


def list_conversations() -> list[dict]:
    """Return ConversationSummary dicts sorted newest-first by updated_at."""
    with _lock:
        data = _load()
    summaries = []
    for conv in data.values():
        messages = conv.get("messages", [])
        last_msg = messages[-1] if messages else None
        if last_msg:
            raw = last_msg["content"]
            preview = (raw[:120] + "...") if len(raw) > 120 else raw
        else:
            preview = ""
        summaries.append({
            "id": conv["id"],
            "title": conv["title"],
            "preview": preview,
            "message_count": len(messages),
            "created_at": conv["created_at"],
            "updated_at": conv["updated_at"],
        })
    summaries.sort(key=lambda c: c["updated_at"], reverse=True)
    return summaries


def add_message(
    conv_id: str,
    role: str,
    content: str,
    citations: list[dict] | None = None,
) -> dict:
    """
    Append a message to the conversation.
    Updates updated_at and auto-sets title from the first user message.
    Returns the new message dict.
    Raises KeyError if conv_id is not found.
    """
    with _lock:
        data = _load()
        if conv_id not in data:
            raise KeyError(f"Conversation {conv_id!r} not found")
        conv = data[conv_id]
        now = _now_iso()
        msg = {
            "id": str(uuid.uuid4()),
            "role": role,
            "content": content,
            "citations": citations or [],
            "created_at": now,
        }
        conv["messages"].append(msg)
        conv["updated_at"] = now
        # Auto-title: first 60 chars of the first user message
        if role == "user" and conv["title"] == "New Chat":
            trimmed = content[:60].strip()
            conv["title"] = trimmed + ("..." if len(content) > 60 else "")
        _save(data)
        return msg


def delete_conversation(conv_id: str) -> bool:
    """Delete a conversation. Returns True if deleted, False if not found."""
    with _lock:
        data = _load()
        if conv_id not in data:
            return False
        del data[conv_id]
        _save(data)
        return True
