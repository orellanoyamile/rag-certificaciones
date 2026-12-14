"""Normalización y tokenización léxica para BM25 (español + inglés técnico)."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import snowballstemmer

_STEMMER = snowballstemmer.stemmer("spanish")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")

# Stopwords en español (sin tildes, porque normalizamos antes) + conectores en inglés.
STOPWORDS = frozenset(
    """
    a al algo algunas algunos ante antes como con contra cual cuales cuando de del desde donde durante e el
    ella ellas ellos en entre era eran es esa esas ese eso esos esta estas este esto estos fue fueron ha han
    hay la las le les lo los mas me mi mis mucho muy ni no nos o os otra otras otro otros para pero poco por
    porque que quien se sea segun ser si sin sobre son su sus tambien tanto te tiene tienen todo todos tu tus
    un una unas uno unos y ya yo p ej etc cada puede pueden debe deben esta estan hace hacer
    the of and or to in for on with is are be by an as at from this that which what how do does
    """.split()
)


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def normalize(text: str) -> str:
    """Minúsculas, sin tildes, espacios colapsados. Se usa también como clave de cache exacta."""
    text = strip_accents(text.lower())
    text = re.sub(r"[¿?¡!\"'`´]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=4096)
def _stem(token: str) -> str:
    # No stemmizamos siglas/códigos (mls-c01, l1/l2, auc-roc, s3, 750).
    if any(ch.isdigit() for ch in token) or len(token) <= 3:
        return token
    return _STEMMER.stemWord(token)


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(normalize(text))
    out: list[str] = []
    for tok in tokens:
        if tok in STOPWORDS:
            continue
        out.append(_stem(tok))
        # Indexamos también las partes de tokens compuestos (p. ej. "auc-roc" -> "auc", "roc").
        if any(sep in tok for sep in "./-"):
            out.extend(_stem(p) for p in re.split(r"[./-]", tok) if p and p not in STOPWORDS)
    return out
