"""Cache de respuestas en dos niveles para bajar latencia y costo del agente.

  L1 exacta     clave = sha256(pregunta normalizada + versión del índice). O(1).
  L2 semántica  si el coseno entre la consulta reescrita y una consulta cacheada >= umbral
                (0.93 por defecto), se reutiliza la respuesta ("¿nota mínima para aprobar?" ~
                "¿qué puntaje necesito para aprobar?").

Incluir la versión del índice en la clave invalida todo automáticamente cuando el ETL semanal
publica una nueva versión de la guía: nunca se sirve una respuesta de un documento viejo.

Backends: memoria (LRU + TTL, por instancia serverless) o Redis (`REDIS_URL`, compartido entre
instancias; en producción Azure Cache for Redis / ElastiCache / Memorystore con Private Endpoint).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict

import numpy as np

from .config import settings
from .text import normalize


class _MemoryBackend:
    def __init__(self, max_items: int, ttl: int):
        self.max_items, self.ttl = max_items, ttl
        self._data: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self._lock:
            item = self._data.get(key)
            if not item:
                return None
            ts, value = item
            if time.time() - ts > self.ttl:
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key: str, value: dict) -> None:
        with self._lock:
            self._data[key] = (time.time(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)

    def items(self):
        with self._lock:
            return [(k, v) for k, (ts, v) in self._data.items() if time.time() - ts <= self.ttl]


class _RedisBackend:  # pragma: no cover - requiere Redis
    def __init__(self, url: str, ttl: int):
        import redis

        self.r, self.ttl = redis.Redis.from_url(url, decode_responses=True), ttl

    def get(self, key: str) -> dict | None:
        raw = self.r.get(f"rag:{key}")
        return json.loads(raw) if raw else None

    def set(self, key: str, value: dict) -> None:
        self.r.setex(f"rag:{key}", self.ttl, json.dumps(value, ensure_ascii=False))
        if "query_vec" in value:
            self.r.sadd("rag:semantic_keys", key)

    def items(self):
        keys = list(self.r.smembers("rag:semantic_keys"))[: settings.cache_max_items]
        out = []
        for k in keys:
            v = self.get(k)
            if v is None:
                self.r.srem("rag:semantic_keys", k)
            else:
                out.append((k, v))
        return out


class ResponseCache:
    def __init__(self):
        if settings.redis_url:
            try:
                self.backend = _RedisBackend(settings.redis_url, settings.cache_ttl_s)
                self.kind = "redis"
            except Exception:
                self.backend, self.kind = _MemoryBackend(settings.cache_max_items, settings.cache_ttl_s), "memory"
        else:
            self.backend, self.kind = _MemoryBackend(settings.cache_max_items, settings.cache_ttl_s), "memory"

    @staticmethod
    def exact_key(question: str, index_version: str) -> str:
        return "exact:" + hashlib.sha256(f"{index_version}|{normalize(question)}".encode()).hexdigest()[:24]

    def get_exact(self, question: str, index_version: str) -> dict | None:
        return self.backend.get(self.exact_key(question, index_version))

    def get_semantic(self, query_vec: np.ndarray, index_version: str) -> tuple[dict | None, float]:
        best, best_sim = None, 0.0
        for _, value in self.backend.items():
            if value.get("index_version") != index_version or "query_vec" not in value:
                continue
            sim = float(np.dot(np.asarray(value["query_vec"], dtype=np.float32), query_vec))
            if sim > best_sim:
                best, best_sim = value, sim
        if best is not None and best_sim >= settings.semantic_cache_threshold:
            return best, best_sim
        return None, best_sim

    def put(self, questions: list[str], query_vec: np.ndarray | None, index_version: str, payload: dict) -> None:
        value = {**payload, "index_version": index_version}
        if query_vec is not None:
            value["query_vec"] = [round(float(x), 5) for x in query_vec]
        for q in {q for q in questions if q}:
            self.backend.set(self.exact_key(q, index_version), value)


_cache: ResponseCache | None = None


def get_cache() -> ResponseCache:
    global _cache
    if _cache is None:
        _cache = ResponseCache()
    return _cache
