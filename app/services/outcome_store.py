"""JSON-backed store for per-document outcome labels.

Schema: { doc_id: { title, source_url, outcome, rationale } }
Stored at ./data/outcomes.json alongside the Chroma directory.
"""
import json
import os
from threading import Lock

_STORE_PATH = os.path.join("data", "outcomes.json")
_lock = Lock()


def _load() -> dict:
    if not os.path.exists(_STORE_PATH):
        return {}
    with open(_STORE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(data: dict) -> None:
    os.makedirs("data", exist_ok=True)
    with open(_STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_label(doc_id: str) -> dict | None:
    with _lock:
        return _load().get(doc_id)


def set_label(doc_id: str, title: str, source_url: str, outcome: str, rationale: str) -> None:
    with _lock:
        data = _load()
        data[doc_id] = {
            "title": title,
            "source_url": source_url,
            "outcome": outcome,
            "rationale": rationale,
        }
        _save(data)


def get_all_labels() -> dict:
    with _lock:
        return _load()
