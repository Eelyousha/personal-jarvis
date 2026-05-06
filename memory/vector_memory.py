"""
Vector memory backed by ChromaDB (persistent, local).

Schema per document:
  - id          : uuid
  - document    : "key: value"  (what the LLM searches by)
  - metadata:
      key         : fact category, e.g. "name", "communication_style"
      value       : current value
      superseded  : "true" | "false"
      superseded_by: id of the newer fact, or ""
      created_at  : ISO timestamp
      user_id     : session / user identifier
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings

# Persistent storage next to this file's package root
_CHROMA_DIR = str(Path(__file__).parent.parent / "chroma_memory")

_client = chromadb.PersistentClient(
    path=_CHROMA_DIR,
    settings=Settings(anonymized_telemetry=False),
)
_collection = _client.get_or_create_collection(
    name="user_memory",
    metadata={"hnsw:space": "cosine"},
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def save_fact(key: str, value: str, user_id: str = "default_user") -> str:
    """
    Store a new fact.  If a fact with the same key already exists for this
    user, the old one is marked superseded before the new one is inserted.
    Returns the id of the new document.
    """
    _supersede_existing(key, user_id)

    doc_id = str(uuid.uuid4())
    document = f"{key}: {value}"
    _collection.add(
        ids=[doc_id],
        documents=[document],
        metadatas=[{
            "key": key,
            "value": value,
            "superseded": "false",
            "superseded_by": "",
            "created_at": datetime.now().isoformat(),
            "user_id": user_id,
        }],
    )
    return doc_id


def recall_relevant(query: str, user_id: str = "default_user", n: int = 8) -> list[dict]:
    """
    Semantic search over *active* (non-superseded) facts for this user.
    Returns list of dicts with keys: key, value, created_at.
    """
    where = {"$and": [{"user_id": user_id}, {"superseded": "false"}]}
    total = _collection.count()
    if total == 0:
        return []

    results = _collection.query(
        query_texts=[query],
        n_results=min(n, total),
        where=where,
        include=["metadatas", "distances"],
    )

    facts = []
    for meta in results["metadatas"][0]:
        facts.append({
            "key": meta["key"],
            "value": meta["value"],
            "created_at": meta["created_at"],
        })
    return facts


def get_all_active(user_id: str = "default_user") -> list[dict]:
    """Returns every active (non-superseded) fact for this user."""
    total = _collection.count()
    if total == 0:
        return []

    results = _collection.get(
        where={"$and": [{"user_id": user_id}, {"superseded": "false"}]},
        include=["metadatas"],
    )
    return [
        {"key": m["key"], "value": m["value"], "created_at": m["created_at"]}
        for m in results["metadatas"]
    ]


def get_history(key: str, user_id: str = "default_user") -> list[dict]:
    """Returns all versions (active + superseded) of a given key, oldest first."""
    total = _collection.count()
    if total == 0:
        return []

    results = _collection.get(
        where={"$and": [{"user_id": user_id}, {"key": key}]},
        include=["metadatas"],
    )
    items = [
        {
            "key": m["key"],
            "value": m["value"],
            "superseded": m["superseded"],
            "created_at": m["created_at"],
        }
        for m in results["metadatas"]
    ]
    items.sort(key=lambda x: x["created_at"])
    return items


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _supersede_existing(key: str, user_id: str) -> None:
    """Mark all active facts with this key as superseded."""
    total = _collection.count()
    if total == 0:
        return

    results = _collection.get(
        where={"$and": [{"user_id": user_id}, {"key": key}, {"superseded": "false"}]},
        include=["metadatas"],
    )
    if not results["ids"]:
        return

    for doc_id, meta in zip(results["ids"], results["metadatas"]):
        updated = dict(meta)
        updated["superseded"] = "true"
        _collection.update(ids=[doc_id], metadatas=[updated])
