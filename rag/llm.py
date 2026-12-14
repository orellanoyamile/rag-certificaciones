"""Clientes LLM del agente: open source (endpoint compatible con OpenAI) o Claude (API de Anthropic).

Ambos exponen la misma interfaz (`classify`, `answer`, `info`); el grafo no sabe cuál usa.

Open source, opción por defecto de la demo:
  * `openai/gpt-oss-120b` (Apache 2.0) para generación y `openai/gpt-oss-20b` para el router de intención,
    servidos por Groq (plan gratuito, baja latencia). Son modelos open-weight multilingües con buen
    seguimiento de instrucciones y structured outputs estrictos (`response_format: json_schema`).
  * Mismo código contra cualquier servidor compatible con OpenAI: vLLM o TGI en un endpoint privado dentro
    de la VNet (producción sin datos fuera de la red), Ollama en local, Hugging Face Inference Providers.
  * `reasoning_effort=low`: el razonamiento se mantiene corto (latencia y tokens) y no se mezcla con la respuesta.
  * Reintentos con backoff ante 429/5xx (límites del plan gratuito) y degradación de parámetros opcionales si
    el servidor no los soporta.

Claude, alternativa paga:
  * `claude-opus-5-5` con structured outputs, prompt caching y refusal fallbacks del lado del servidor.

Sin credenciales, el agente degrada a un modo extractivo y el RAG sigue funcionando.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field

from .config import settings

log = logging.getLogger("rag.llm")
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class LLMResult:
    text: str
    model: str
    usage: dict = field(default_factory=dict)
    stop_reason: str | None = None


def _oss_key() -> str | None:
    return os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")


def _anthropic_key() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("LLM_FORCE_ENABLE"))


def active_provider() -> str | None:
    """`oss`, `anthropic` o None (modo extractivo)."""
    p = settings.llm_provider
    if p == "oss":
        return "oss" if _oss_key() or "localhost" in settings.oss_base_url else None
    if p == "anthropic":
        return "anthropic" if _anthropic_key() else None
    if _oss_key():
        return "oss"
    if _anthropic_key():
        return "anthropic"
    return None


def has_credentials() -> bool:
    return active_provider() is not None


def _history_messages(history: list[dict]) -> list[dict]:
    messages = [
        {"role": m["role"], "content": m["content"]}
        for m in history[-settings.history_turns :]
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    # Alternancia: el primer mensaje del historial es del usuario y el último del asistente.
    while messages and messages[0]["role"] != "user":
        messages.pop(0)
    while messages and messages[-1]["role"] == "user":
        messages.pop()
    return messages


def _intent_user_prompt(message: str, history: list[dict]) -> str:
    convo = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-settings.history_turns :])
    return f"<historial>\n{convo or '(sin historial)'}\n</historial>\n\n<mensaje>\n{message}\n</mensaje>"


_THINK = re.compile(r"<think>.*?</think>", re.S)


# ============================================================================ open source
class OpenAICompatLLM:
    """Modelos open source servidos por cualquier endpoint `/chat/completions` compatible con OpenAI."""

    provider = "oss"

    def __init__(self):
        import httpx

        headers = {"Content-Type": "application/json"}
        if key := _oss_key():
            headers["Authorization"] = f"Bearer {key}"
        self.client = httpx.Client(base_url=settings.oss_base_url.rstrip("/"), headers=headers, timeout=settings.llm_timeout_s)
        self._unsupported: set[str] = set()

    def info(self) -> dict:
        return {"provider": "oss", "base_url": settings.oss_base_url,
                "generation_model": settings.oss_generation_model, "intent_model": settings.oss_intent_model}

    def _post(self, payload: dict) -> dict:
        payload = {k: v for k, v in payload.items() if k not in self._unsupported}
        deadline = time.monotonic() + settings.llm_timeout_s
        for attempt in range(4):
            r = self.client.post("/chat/completions", json=payload)
            if r.status_code == 400 and attempt < 3:
                body = r.text.lower()
                # Parámetros opcionales que algunos servidores no aceptan: se quitan y se reintenta.
                for opt in ("reasoning_effort", "response_format"):
                    if opt in payload and opt.replace("_", "") in body.replace("_", ""):
                        log.warning("El servidor no acepta %s; se reintenta sin él", opt)
                        self._unsupported.add(opt)
                        payload.pop(opt)
                        break
                else:
                    r.raise_for_status()
                continue
            if r.status_code in (429, 500, 502, 503) and attempt < 3:
                wait = min(float(r.headers.get("retry-after", 2 ** attempt)), 8.0)
                if time.monotonic() + wait > deadline:
                    break
                log.warning("LLM %s, reintento en %.1fs", r.status_code, wait)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        r.raise_for_status()
        return r.json()

    @staticmethod
    def _result(data: dict) -> LLMResult:
        choice = data["choices"][0]
        text = _THINK.sub("", choice["message"].get("content") or "").strip()
        u = data.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
        if details := u.get("prompt_tokens_details"):
            usage["cache_read_input_tokens"] = details.get("cached_tokens", 0) or 0
        return LLMResult(text, data.get("model", ""), usage, choice.get("finish_reason"))

    def classify(self, message: str, history: list[dict], system: str, schema: dict) -> tuple[dict, LLMResult]:
        res = self._result(self._post({
            "model": settings.oss_intent_model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": _intent_user_prompt(message, history)}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "intencion", "strict": True, "schema": schema}},
            "reasoning_effort": settings.oss_reasoning_effort,
            "max_tokens": 1024,
            "temperature": 0,
        }))
        match = re.search(r"\{.*\}", res.text, re.S)  # tolera texto alrededor si el servidor no aplica el schema
        parsed = json.loads(match.group(0) if match else res.text)
        allowed = schema["properties"]["intent"]["enum"]
        if parsed.get("intent") not in allowed:  # el nodo de intención cae a la heurística
            raise ValueError(f"intención inválida: {parsed.get('intent')!r}")
        parsed.setdefault("standalone_query", message)
        parsed.setdefault("language", "es")
        return parsed, res

    def answer(self, system: str, history: list[dict], user_content: str) -> LLMResult:
        messages = [{"role": "system", "content": system}, *_history_messages(history),
                    {"role": "user", "content": user_content}]
        res = self._result(self._post({
            "model": settings.oss_generation_model,
            "messages": messages,
            "reasoning_effort": settings.oss_reasoning_effort,
            "max_tokens": settings.oss_max_tokens,
            "temperature": 0.2,
        }))
        if not res.text:
            raise RuntimeError(f"respuesta vacía del modelo (finish_reason={res.stop_reason})")
        return res


# ============================================================================ Claude
class ClaudeLLM:
    def __init__(self):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(timeout=settings.llm_timeout_s, max_retries=2)
        self._fallbacks_ok = settings.enable_refusal_fallbacks

    provider = "anthropic"

    def info(self) -> dict:
        return {"provider": "anthropic", "generation_model": settings.generation_model, "intent_model": settings.intent_model}

    # ------------------------------------------------------------------ low level
    def _create(self, **kwargs):
        if self._fallbacks_ok:
            try:
                return self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
            except self._anthropic.BadRequestError as exc:  # p. ej. plataforma sin fallbacks
                log.warning("Fallbacks no disponibles, se desactivan: %s", exc)
                self._fallbacks_ok = False
        return self.client.messages.create(**kwargs)

    @staticmethod
    def _usage(resp) -> dict:
        u = getattr(resp, "usage", None)
        if not u:
            return {}
        return {
            "input_tokens": getattr(u, "input_tokens", 0),
            "output_tokens": getattr(u, "output_tokens", 0),
            "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
            "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
        }

    @staticmethod
    def _text(resp) -> str:
        return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()

    # ------------------------------------------------------------------ tasks
    def classify(self, message: str, history: list[dict], system: str, schema: dict) -> tuple[dict, LLMResult]:
        user = _intent_user_prompt(message, history)
        resp = self._create(
            model=settings.intent_model,
            max_tokens=1024,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": settings.intent_effort, "format": {"type": "json_schema", "schema": schema}},
        )
        result = LLMResult(self._text(resp), resp.model, self._usage(resp), resp.stop_reason)
        if resp.stop_reason == "refusal":
            return {"intent": "fuera_de_alcance", "standalone_query": message, "language": "es"}, result
        return json.loads(result.text), result

    def answer(self, system: str, history: list[dict], user_content: str) -> LLMResult:
        messages = _history_messages(history)
        messages.append({"role": "user", "content": user_content})
        resp = self._create(
            model=settings.generation_model,
            max_tokens=settings.generation_max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            output_config={"effort": settings.generation_effort},
        )
        text = self._text(resp)
        if resp.stop_reason == "refusal":
            text = "No puedo responder esa consulta. Si es sobre una certificación, probá reformularla."
        return LLMResult(text, resp.model, self._usage(resp), resp.stop_reason)


_llm: OpenAICompatLLM | ClaudeLLM | None = None


def get_llm() -> OpenAICompatLLM | ClaudeLLM | None:
    global _llm
    if _llm is None:
        provider = active_provider()
        if provider == "oss":
            _llm = OpenAICompatLLM()
        elif provider == "anthropic":
            _llm = ClaudeLLM()
    return _llm
