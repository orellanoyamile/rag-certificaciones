"""Persistencia de metadata de conversación (auditoría, analítica, feedback, evaluación online).

  * `MemoryConversationStore`  -> default del demo (sin base de datos, como pide el alcance).
  * `PostgresConversationStore` -> producción (PostgreSQL gestionado con Private Endpoint).
    Esquema en `infra/sql/schema.sql`. Se activa con `DATABASE_URL`.

Nunca se persiste PII: las preguntas llegan ya redactadas por los guardrails.
"""
from __future__ import annotations

import json
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Protocol

from .config import settings


class ConversationStore(Protocol):
    def log_turn(self, record: dict) -> str: ...
    def add_feedback(self, turn_id: str, rating: int, comment: str | None = None) -> bool: ...
    def recent(self, limit: int = 50) -> list[dict]: ...


class MemoryConversationStore:
    def __init__(self, max_items: int = 1000):
        self._turns: deque[dict] = deque(maxlen=max_items)
        self._lock = threading.Lock()

    def log_turn(self, record: dict) -> str:
        turn_id = record.get("turn_id") or str(uuid.uuid4())
        with self._lock:
            self._turns.append({**record, "turn_id": turn_id, "created_at": datetime.now(timezone.utc).isoformat()})
        return turn_id

    def add_feedback(self, turn_id: str, rating: int, comment: str | None = None) -> bool:
        with self._lock:
            for t in self._turns:
                if t["turn_id"] == turn_id:
                    t["feedback"] = {"rating": rating, "comment": comment}
                    return True
        return False

    def recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return list(self._turns)[-limit:]


class PostgresConversationStore:  # pragma: no cover - requiere PostgreSQL
    def __init__(self, dsn: str):
        import psycopg

        self._dsn = dsn
        self._psycopg = psycopg

    def log_turn(self, record: dict) -> str:
        turn_id = record.get("turn_id") or str(uuid.uuid4())
        with self._psycopg.connect(self._dsn) as conn:
            conn.execute(
                """
                INSERT INTO conversations (session_id, channel) VALUES (%s, %s)
                ON CONFLICT (session_id) DO UPDATE SET last_activity_at = now()
                """,
                (record["session_id"], record.get("channel", "web")),
            )
            conn.execute(
                """
                INSERT INTO turns (turn_id, session_id, question_redacted, standalone_query, intent,
                                   answer, citations, retrieved, cache_hit, model, index_version,
                                   latency_ms, node_timings, usage, guardrail_flags)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    turn_id, record["session_id"], record["question"], record.get("standalone_query"),
                    record.get("intent"), record.get("answer"), json.dumps(record.get("citations", [])),
                    json.dumps(record.get("retrieved", [])), record.get("cache_hit"), record.get("model"),
                    record.get("index_version"), record.get("latency_ms"), json.dumps(record.get("timings", {})),
                    json.dumps(record.get("usage", {})), record.get("guardrail_flags", []),
                ),
            )
        return turn_id

    def add_feedback(self, turn_id: str, rating: int, comment: str | None = None) -> bool:
        with self._psycopg.connect(self._dsn) as conn:
            cur = conn.execute(
                "INSERT INTO feedback (turn_id, rating, comment) VALUES (%s,%s,%s)", (turn_id, rating, comment)
            )
            return cur.rowcount == 1

    def recent(self, limit: int = 50) -> list[dict]:
        with self._psycopg.connect(self._dsn) as conn:
            rows = conn.execute(
                "SELECT turn_id, session_id, intent, cache_hit, latency_ms, created_at FROM turns ORDER BY created_at DESC LIMIT %s",
                (limit,),
            ).fetchall()
        return [dict(zip(["turn_id", "session_id", "intent", "cache_hit", "latency_ms", "created_at"], r)) for r in rows]


_store: ConversationStore | None = None


def get_store() -> ConversationStore:
    global _store
    if _store is None:
        _store = PostgresConversationStore(settings.database_url) if settings.database_url else MemoryConversationStore()
    return _store
