"""Cliente OSS (endpoint compatible con OpenAI) probado con un transporte HTTP simulado: sin red ni API key real."""
import json

import httpx
import pytest

from rag import llm as llm_mod
from rag import prompts
from rag.config import settings


def _client(handler):
    c = llm_mod.OpenAICompatLLM.__new__(llm_mod.OpenAICompatLLM)
    c.client = httpx.Client(base_url="https://fake/v1", transport=httpx.MockTransport(handler))
    c._unsupported = set()
    return c


def _completion(content, model="openai/gpt-oss-120b"):
    return {"model": model, "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def test_classify_uses_strict_json_schema_and_parses():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json=_completion(json.dumps(
            {"intent": "consulta_certificacion", "standalone_query": "puntaje mínimo para aprobar", "language": "es"})))

    parsed, res = _client(handler).classify("nota para aprobar?", [], prompts.INTENT_SYSTEM, prompts.INTENT_SCHEMA)
    assert parsed["intent"] == "consulta_certificacion"
    assert seen["model"] == settings.oss_intent_model
    assert seen["response_format"]["json_schema"]["strict"] is True
    assert res.usage == {"input_tokens": 100, "output_tokens": 20}


def test_invalid_intent_raises_so_graph_falls_back_to_heuristic():
    def handler(req):
        return httpx.Response(200, json=_completion('{"intent": "otra", "standalone_query": "x", "language": "es"}'))

    with pytest.raises(ValueError):
        _client(handler).classify("x", [], prompts.INTENT_SYSTEM, prompts.INTENT_SCHEMA)


def test_unsupported_param_is_dropped_and_retried():
    calls = []

    def handler(req):
        body = json.loads(req.content)
        calls.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(400, json={"error": {"message": "reasoning_effort is not supported"}})
        return httpx.Response(200, json=_completion("El puntaje mínimo es 750 [1]."))

    res = _client(handler).answer(prompts.ANSWER_SYSTEM, [], "pregunta")
    assert res.text == "El puntaje mínimo es 750 [1]."
    assert len(calls) == 2 and "reasoning_effort" not in calls[1]


def test_rate_limit_retry_and_think_tags_removed(monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    state = {"n": 0}

    def handler(req):
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "1"})
        return httpx.Response(200, json=_completion("<think>razonando</think>Respuesta [1]"))

    res = _client(handler).answer(prompts.ANSWER_SYSTEM, [{"role": "assistant", "content": "hola"}], "q")
    assert res.text == "Respuesta [1]" and state["n"] == 2


def test_provider_selection(monkeypatch):
    for v in ("LLM_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "LLM_FORCE_ENABLE"):
        monkeypatch.delenv(v, raising=False)
    assert llm_mod.active_provider() is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert llm_mod.active_provider() == "anthropic"
    monkeypatch.setenv("GROQ_API_KEY", "y")
    assert llm_mod.active_provider() == "oss"  # auto: prioriza el modelo open source


def test_dotenv_loader_does_not_override_and_skips_empty(tmp_path, monkeypatch):
    import os

    from rag import config

    f = tmp_path / ".env"
    f.write_text('# comentario\nGROQ_API_KEY=\nOSS_INTENT_MODEL="modelo-x"\nexport LLM_BASE_URL=http://local\n', encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("GROQ_API_KEY", "OSS_INTENT_MODEL")}
    env.update(RAG_LOAD_DOTENV="1", LLM_BASE_URL="https://ya-definida")
    monkeypatch.setattr(os, "environ", env)  # entorno aislado: no contamina otros tests
    config._load_dotenv(f)
    assert "GROQ_API_KEY" not in env                   # vacío: no se carga
    assert env["OSS_INTENT_MODEL"] == "modelo-x"
    assert env["LLM_BASE_URL"] == "https://ya-definida"  # no pisa el entorno
