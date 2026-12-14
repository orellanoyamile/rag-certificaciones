"""Guardrails de entrada: longitud, prompt injection y redacción de PII antes de loguear/persistir."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .config import settings
from .text import normalize

_INJECTION_PATTERNS = [
    r"ignor(a|e|á)\w* (todas? )?(las |tus |the )?(instrucciones|indicaciones|previous|prior|above)",
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts?)",
    r"(system|sistema) prompt",
    r"(revela|mostra|muestra|reveal|print) (tu|tus|your) (prompt|instrucciones|instructions)",
    r"act(u|ú)a como|actua como|you are now|ahora sos|ahora eres",
    r"jailbreak|\bdan\b mode|developer mode",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

_PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"\b\d{2}-?\d{8}-?\d\b"), "[CUIL]"),
    (re.compile(r"\b\d{1,2}\.?\d{3}\.?\d{3}\b"), "[DNI]"),
    (re.compile(r"\+?\d[\d\s-]{8,}\d"), "[TELEFONO]"),
]


@dataclass
class GuardrailResult:
    ok: bool
    question: str
    redacted: str
    flags: list[str]
    reason: str | None = None


def redact_pii(text: str) -> str:
    for rx, tag in _PII:
        text = rx.sub(tag, text)
    return text


def check_input(question: str) -> GuardrailResult:
    q = (question or "").strip()
    flags: list[str] = []
    if not q:
        return GuardrailResult(False, q, q, ["empty"], "La pregunta está vacía.")
    if len(q) > settings.max_question_chars:
        return GuardrailResult(
            False, q, redact_pii(q[:200]), ["too_long"],
            f"La pregunta supera los {settings.max_question_chars} caracteres. ¿Podés resumirla?",
        )
    if _INJECTION_RE.search(normalize(q)) or _INJECTION_RE.search(q):
        flags.append("prompt_injection")
    redacted = redact_pii(q)
    if redacted != q:
        flags.append("pii_redacted")
    return GuardrailResult(True, q, redacted, flags)
