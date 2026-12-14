"""API HTTP del agente (FastAPI). En Vercel corre como función serverless Python.

Equivale a la "Function App" del diagrama de infraestructura: stateless, escala horizontal,
estado compartido afuera (cache Redis, PostgreSQL, vector DB).
"""
from __future__ import annotations

import hmac
import logging
import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.agent import run_agent, warmup  # noqa: E402
from rag.cache import get_cache  # noqa: E402
from rag.config import settings  # noqa: E402
from rag.llm import get_llm, has_credentials  # noqa: E402
from rag.retrieval import get_index  # noqa: E402
from rag.store import get_store  # noqa: E402

logging.basicConfig(level=logging.INFO, format='{"level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}')
log = logging.getLogger("api")

app = FastAPI(title="Certia — Agente RAG de certificaciones", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=settings.allowed_origins, allow_methods=["GET", "POST"], allow_headers=["*"]
)

warmup()  # cold start: índice + modelo ONNX + grafo quedan en memoria para los siguientes requests

_hits: dict[str, deque] = defaultdict(deque)


def _rate_limited(ip: str) -> bool:
    now, window = time.time(), settings.rate_limit_window_s
    q = _hits[ip]
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= settings.rate_limit_per_window:
        return True
    q.append(now)
    return False


class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=6000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=64)
    history: list[Message] = Field(default_factory=list, max_length=20)


class FeedbackRequest(BaseModel):
    turn_id: str
    rating: int = Field(ge=-1, le=1)
    comment: str | None = Field(default=None, max_length=1000)


@app.get("/api/health")
def health():
    ix = get_index()
    return {
        "status": "ok",
        "index_version": ix.version,
        "chunks": len(ix.chunks),
        "embedding_model": ix.manifest.get("embedding_model"),
        "llm_enabled": has_credentials(),
        "llm": get_llm().info() if has_credentials() else {"provider": None, "mode": "extractivo"},
        "cache_backend": get_cache().kind,
        "store_backend": type(get_store()).__name__,
    }


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request):
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "anon")).split(",")[0]
    # La evaluación RAGAS del pipeline CI/CD se autentica con EVAL_TOKEN: recibe los contextos
    # recuperados (los necesita para faithfulness/context_*), no usa cache ni cuenta para el rate limit.
    eval_token = os.getenv("EVAL_TOKEN", "")
    is_eval = bool(eval_token) and hmac.compare_digest(request.headers.get("x-eval-token", ""), eval_token)
    if not is_eval and _rate_limited(ip):
        raise HTTPException(429, "Demasiadas consultas seguidas. Probá de nuevo en unos minutos.")
    result = run_agent(req.question, req.session_id, [m.model_dump() for m in req.history], bypass_cache=is_eval)
    log.info(
        "turn intent=%s cache=%s model=%s total_ms=%s",
        result["intent"], result["cache_hit"], result["model"], result["timings"].get("total"),
    )
    if not is_eval:
        result.pop("contexts", None)
    return result


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    ok = get_store().add_feedback(req.turn_id, req.rating, req.comment)
    return {"ok": ok}


@app.get("/api/metrics")
def metrics():
    turns = get_store().recent(500)
    if not turns:
        return {"turns": 0}
    lat = sorted(t.get("latency_ms") or 0 for t in turns)
    intents: dict[str, int] = defaultdict(int)
    for t in turns:
        intents[t.get("intent") or "?"] += 1
    return {
        "turns": len(turns),
        "cache_hit_rate": round(sum(1 for t in turns if t.get("cache_hit")) / len(turns), 3),
        "latency_p50_ms": lat[len(lat) // 2],
        "latency_p95_ms": lat[min(len(lat) - 1, int(len(lat) * 0.95))],
        "intents": dict(intents),
        "note": "Métricas de esta instancia serverless (en producción: PostgreSQL + dashboards de observabilidad).",
    }

