"""Agente RAG orquestado con LangGraph.

Grafo (ver docs/diagramas/02_diagrama_tecnico_funcional.png):

  START -> guardrails --(bloqueado)--------------------------------------------> finalize
                |
                v
          exact_cache --(hit)----------------------------------------------------> finalize
                |
                v
          detect_intent --(saludo | gestion_rrhh | fuera_de_alcance)--> direct_reply -> finalize
                |
                v (consulta_certificacion)
          semantic_cache --(hit)-------------------------------------------------> finalize
                |
                v
          retrieve (BM25 + denso + RRF + small-to-big)
                |
                +--(sin contexto relevante)--> no_context -----------------------> finalize
                v
          generate (LLM open source o Claude + citas) -> cache_write -> finalize (persistencia de metadata)

¿Por qué LangGraph? Flujo explícito y auditable (cada nodo es testeable), ruteo condicional,
estado tipado, y en producción checkpointer (Postgres) para memoria de conversación,
human-in-the-loop y reintentos por nodo.
"""
from __future__ import annotations

import re
import time
import uuid
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from . import prompts
from .cache import get_cache
from .config import settings
from .embeddings import get_embedder
from .guardrails import check_input
from .llm import get_llm
from .retrieval import get_index
from .store import get_store


class AgentState(TypedDict, total=False):
    session_id: str
    bypass_cache: bool
    question: str
    history: list[dict]
    guard: dict
    intent: str
    standalone_query: str
    language: str
    query_vec: Any
    retrieved: list[dict]
    contexts: list[dict]
    retrieval_stats: dict
    answer: str
    citations: list[dict]
    cache_hit: str | None
    route: str
    timings: dict
    usage: dict
    model: str
    mode: str
    turn_id: str
    started_at: float


def _timed(name: str):
    def deco(fn):
        def wrapper(state: AgentState) -> dict:
            t0 = time.perf_counter()
            out = fn(state) or {}
            timings = {**state.get("timings", {}), **out.get("timings", {})}
            timings[name] = round((time.perf_counter() - t0) * 1000, 1)
            out["timings"] = timings
            return out

        wrapper.__name__ = name
        return wrapper

    return deco


def _merge_usage(state: AgentState, step: str, usage: dict) -> dict:
    merged = dict(state.get("usage", {}))
    merged[step] = usage
    return merged


# ---------------------------------------------------------------------------- heurísticas offline
_GREET = re.compile(
    r"^\s*(hola|buen[oa]s( d[ií]as| tardes| noches)?|hey|hi|hello|gracias|muchas gracias|chau|adi[oó]s|ok|genial)\b[\s!.,]*"
    r"(¿?\s*(qu[eé] (pod[eé]s|puedes|sab[eé]s) hacer|qui[eé]n sos|c[oó]mo (est[aá]s|and[aá]s|me ayud[aá]s))\s*\??)?[\s!.]*$",
    re.I,
)
_HR = re.compile(r"reintegr|reembols|voucher|vale de examen|inscrib|inscripci|licencia|d[ií]as de estudio|presupuesto|aprobaci[oó]n de mi (l[ií]der|jefe|manager)|pagar? el examen|costo del examen|cu[aá]nto cuesta", re.I)


def _heuristic_intent(question: str, history: list[dict]) -> dict:
    if _GREET.match(question):
        intent = "saludo"
    elif _HR.search(question):
        intent = "gestion_rrhh"
    else:
        intent = "consulta_certificacion"  # el gate de relevancia del retriever filtra lo fuera de tema
    query = question
    if history and intent == "consulta_certificacion" and len(question.split()) < 6:
        last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        query = f"{last_user} {question}"
    return {"intent": intent, "standalone_query": query, "language": "es"}


# ---------------------------------------------------------------------------- nodos
@_timed("guardrails")
def guardrails_node(state: AgentState) -> dict:
    g = check_input(state["question"])
    out: dict = {"guard": {"ok": g.ok, "flags": g.flags, "redacted": g.redacted}}
    if not g.ok:
        out.update(route="blocked", answer=g.reason, intent="invalido")
    elif "prompt_injection" in g.flags:
        out.update(route="blocked", answer=prompts.BLOCKED_REPLY, intent="fuera_de_alcance")
    else:
        out["route"] = "continue"
    return out


@_timed("exact_cache")
def exact_cache_node(state: AgentState) -> dict:
    # Sólo en el primer turno: con historial la pregunta puede depender del contexto ("¿y el dominio 2?").
    if state.get("history") or state.get("bypass_cache"):
        return {"route": "miss"}
    hit = get_cache().get_exact(state["question"], get_index().version)
    if hit:
        return {
            "route": "hit", "cache_hit": "exact", "answer": hit["answer"], "citations": hit["citations"],
            "intent": hit.get("intent", "consulta_certificacion"), "standalone_query": hit.get("standalone_query"),
            "retrieved": hit.get("retrieved", []), "model": hit.get("model"),
        }
    return {"route": "miss"}


@_timed("detect_intent")
def detect_intent_node(state: AgentState) -> dict:
    llm = get_llm()
    question, history = state["question"], state.get("history", [])
    if llm is None:
        parsed = _heuristic_intent(question, history)
        return {**parsed, "mode": "offline"}
    try:
        parsed, res = llm.classify(question, history, prompts.INTENT_SYSTEM, prompts.INTENT_SCHEMA)
        return {**parsed, "mode": "llm", "usage": _merge_usage(state, "intent", res.usage)}
    except Exception as exc:  # resiliencia: si falla el router, seguimos con heurística
        parsed = _heuristic_intent(question, history)
        return {**parsed, "mode": f"heuristic ({type(exc).__name__})"}


@_timed("direct_reply")
def direct_reply_node(state: AgentState) -> dict:
    replies = {
        "saludo": prompts.GREETING_REPLY,
        "gestion_rrhh": prompts.HR_REPLY.format(hr=settings.hr_contact),
        "fuera_de_alcance": prompts.OUT_OF_SCOPE_REPLY,
    }
    return {"answer": replies.get(state["intent"], prompts.OUT_OF_SCOPE_REPLY), "citations": []}


@_timed("semantic_cache")
def semantic_cache_node(state: AgentState) -> dict:
    query = state.get("standalone_query") or state["question"]
    vec = get_embedder().embed_query(query)
    if state.get("bypass_cache"):
        return {"route": "miss", "query_vec": vec}
    hit, sim = get_cache().get_semantic(vec, get_index().version)
    if hit:
        return {
            "route": "hit", "cache_hit": f"semantic ({sim:.3f})", "query_vec": vec, "answer": hit["answer"],
            "citations": hit["citations"], "retrieved": hit.get("retrieved", []), "model": hit.get("model"),
        }
    return {"route": "miss", "query_vec": vec}


@_timed("retrieve")
def retrieve_node(state: AgentState) -> dict:
    index = get_index()
    query = state.get("standalone_query") or state["question"]
    results, stats = index.hybrid_search(query, state["query_vec"])
    relevant = stats["max_dense"] >= settings.min_dense_score or stats["max_bm25"] >= settings.min_bm25_score
    return {
        "contexts": [{"text": r.text, "breadcrumb": r.breadcrumb, "pages": r.pages, "id": r.id} for r in results],
        "retrieved": [r.to_dict() for r in results],
        "retrieval_stats": stats,
        "route": "generate" if relevant else "no_context",
    }


@_timed("no_context")
def no_context_node(state: AgentState) -> dict:
    return {"answer": prompts.NO_CONTEXT_REPLY.format(hr=settings.hr_contact), "citations": []}


def _format_sources(contexts: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(contexts, start=1):
        section = " > ".join(c["breadcrumb"].split(" > ")[1:]) or c["breadcrumb"]
        pages = ", ".join(map(str, c["pages"]))
        blocks.append(f'<fuente id="{i}" seccion="{section}" paginas="{pages}">\n{c["text"]}\n</fuente>')
    return "<fuentes>\n" + "\n".join(blocks) + "\n</fuentes>"


_ALT_CITATION = re.compile(r"[【\[]\s*(\d+)\s*(?:†[^】\]]*)?[】\]]")


def _normalize_citations(answer: str) -> str:
    """Algunos modelos (p. ej. gpt-oss) citan como 【1】 o 【1†fuente】: se normaliza a [1]."""
    return _ALT_CITATION.sub(r"[\1]", answer)


def _extract_citations(answer: str, contexts: list[dict]) -> list[dict]:
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 0 < int(n) <= len(contexts)})
    return [
        {
            "n": n,
            "section": " > ".join(contexts[n - 1]["breadcrumb"].split(" > ")[1:]),
            "pages": contexts[n - 1]["pages"],
            "chunk_id": contexts[n - 1]["id"],
        }
        for n in used
    ]


def _extractive_answer(contexts: list[dict]) -> str:
    top = contexts[:2]
    parts = [
        "_Modo sin LLM (no hay credenciales de API configuradas): te muestro los fragmentos más relevantes de la guía._\n"
    ]
    for i, c in enumerate(top, start=1):
        section = c["breadcrumb"].split(" > ")[-1]
        parts.append(f"**{section}** [{i}]\n{c['text'][:700]}")
    return "\n\n".join(parts)


@_timed("generate")
def generate_node(state: AgentState) -> dict:
    contexts = state["contexts"]
    llm = get_llm()
    if llm is None:
        answer = _extractive_answer(contexts)
        return {"answer": answer, "citations": _extract_citations(answer, contexts), "model": "extractive"}
    user_content = (
        f"{_format_sources(contexts)}\n\n"
        f"<pregunta_original>{state['question']}</pregunta_original>\n"
        f"<consulta_reescrita>{state.get('standalone_query', state['question'])}</consulta_reescrita>\n\n"
        "Respondé la pregunta del empleado usando solo las fuentes y citándolas."
    )
    try:
        res = llm.answer(prompts.ANSWER_SYSTEM, state.get("history", []), user_content)
    except Exception as exc:
        answer = _extractive_answer(contexts) + f"\n\n_(El modelo no respondió: {type(exc).__name__})_"
        return {"answer": answer, "citations": _extract_citations(answer, contexts), "model": "extractive"}
    text = _normalize_citations(res.text)
    return {
        "answer": text,
        "citations": _extract_citations(text, contexts),
        "model": res.model,
        "usage": _merge_usage(state, "generate", res.usage),
    }


@_timed("cache_write")
def cache_write_node(state: AgentState) -> dict:
    if state.get("model") in (None, "extractive"):
        return {}
    qs = [state["question"]] if not state.get("history") else []
    qs.append(state.get("standalone_query", ""))
    get_cache().put(
        qs,
        state.get("query_vec"),
        get_index().version,
        {
            "answer": state["answer"], "citations": state.get("citations", []), "intent": state.get("intent"),
            "standalone_query": state.get("standalone_query"), "retrieved": state.get("retrieved", []),
            "model": state.get("model"),
        },
    )
    return {}


@_timed("finalize")
def finalize_node(state: AgentState) -> dict:
    total_ms = round((time.perf_counter() - state["started_at"]) * 1000, 1)
    record = {
        "turn_id": state.get("turn_id"),
        "session_id": state.get("session_id"),
        "question": state.get("guard", {}).get("redacted", ""),
        "standalone_query": state.get("standalone_query"),
        "intent": state.get("intent"),
        "answer": state.get("answer"),
        "citations": state.get("citations", []),
        "retrieved": [r.get("id") for r in state.get("retrieved", [])],
        "cache_hit": state.get("cache_hit"),
        "model": state.get("model"),
        "index_version": get_index().version,
        "latency_ms": total_ms,
        "timings": state.get("timings", {}),
        "usage": state.get("usage", {}),
        "guardrail_flags": state.get("guard", {}).get("flags", []),
    }
    try:
        get_store().log_turn(record)
    except Exception:  # la persistencia nunca debe romper la respuesta al usuario
        pass
    return {"timings": {**state.get("timings", {}), "total": total_ms}}


# ---------------------------------------------------------------------------- grafo
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("guardrails", guardrails_node)
    g.add_node("exact_cache", exact_cache_node)
    g.add_node("detect_intent", detect_intent_node)
    g.add_node("direct_reply", direct_reply_node)
    g.add_node("semantic_cache", semantic_cache_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("no_context", no_context_node)
    g.add_node("generate", generate_node)
    g.add_node("cache_write", cache_write_node)
    g.add_node("finalize", finalize_node)

    g.add_edge(START, "guardrails")
    g.add_conditional_edges("guardrails", lambda s: s["route"], {"blocked": "finalize", "continue": "exact_cache"})
    g.add_conditional_edges("exact_cache", lambda s: s["route"], {"hit": "finalize", "miss": "detect_intent"})
    g.add_conditional_edges(
        "detect_intent",
        lambda s: "rag" if s.get("intent") == "consulta_certificacion" else "direct",
        {"rag": "semantic_cache", "direct": "direct_reply"},
    )
    g.add_edge("direct_reply", "finalize")
    g.add_conditional_edges("semantic_cache", lambda s: s["route"], {"hit": "finalize", "miss": "retrieve"})
    g.add_conditional_edges("retrieve", lambda s: s["route"], {"generate": "generate", "no_context": "no_context"})
    g.add_edge("no_context", "finalize")
    g.add_edge("generate", "cache_write")
    g.add_edge("cache_write", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_agent(
    question: str, session_id: str | None = None, history: list[dict] | None = None, bypass_cache: bool = False
) -> dict:
    """Punto de entrada único (API, notebook, evaluación). `bypass_cache` se usa en la evaluación."""
    state: AgentState = {
        "bypass_cache": bypass_cache,
        "session_id": session_id or str(uuid.uuid4()),
        "turn_id": str(uuid.uuid4()),
        "question": question,
        "history": [m for m in (history or []) if m.get("role") in ("user", "assistant")][-settings.history_turns :],
        "timings": {},
        "usage": {},
        "started_at": time.perf_counter(),
        "cache_hit": None,
    }
    out = get_graph().invoke(state)
    return {
        "turn_id": out.get("turn_id"),
        "session_id": out.get("session_id"),
        "answer": out.get("answer", ""),
        "citations": out.get("citations", []),
        "intent": out.get("intent"),
        "standalone_query": out.get("standalone_query"),
        "cache_hit": out.get("cache_hit"),
        "model": out.get("model"),
        "mode": out.get("mode"),
        "retrieved": out.get("retrieved", []),
        "retrieval_stats": out.get("retrieval_stats", {}),
        "contexts": [c["text"] for c in out.get("contexts", [])],
        "timings": out.get("timings", {}),
        "usage": out.get("usage", {}),
        "guardrail_flags": out.get("guard", {}).get("flags", []),
        "index_version": get_index().version,
    }


def responder(pregunta: str) -> str:
    """Función pedida por el desafío: recibe una pregunta y devuelve la respuesta."""
    return run_agent(pregunta)["answer"]


def warmup() -> None:
    """Carga índice, modelo de embeddings y grafo (reduce la latencia del primer request)."""
    get_index()
    get_embedder().embed_query("warmup")
    get_graph()
    _ = np.zeros(1)
