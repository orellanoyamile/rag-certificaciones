"""Configuración centralizada (12-factor: todo se sobreescribe por variables de entorno)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path = ROOT / ".env") -> bool:
    """Carga `.env` de la raíz del proyecto (solo desarrollo local; sin dependencias).

    No pisa variables ya definidas en el entorno, ignora valores vacíos y se puede desactivar con
    RAG_LOAD_DOTENV=0 (los tests y la evaluación de PR corren siempre sin LLM).
    """
    if os.getenv("RAG_LOAD_DOTENV", "1") == "0" or not path.is_file():
        return False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)
    return True


load_dotenv()


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    # --- Rutas de artefactos (generados por el pipeline ETL) ---
    raw_dir: Path = ROOT / "data" / "raw"
    index_dir: Path = Path(_env("INDEX_DIR", str(ROOT / "artifacts" / "index")))
    embedding_model_dir: Path = Path(
        _env("EMBEDDING_MODEL_DIR", str(ROOT / "artifacts" / "embedding_model"))
    )

    # --- Modelo de embeddings (open source, ONNX int8, ejecuta en CPU) ---
    embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (int8)"
    embedding_max_tokens: int = int(_env("EMBEDDING_MAX_TOKENS", "256"))

    # --- Chunking estructural ---
    chunk_max_words: int = int(_env("CHUNK_MAX_WORDS", "180"))
    chunk_min_words: int = int(_env("CHUNK_MIN_WORDS", "15"))
    chunk_overlap_items: int = int(_env("CHUNK_OVERLAP_ITEMS", "1"))

    # --- Hybrid search ---
    bm25_top_n: int = int(_env("BM25_TOP_N", "20"))
    dense_top_n: int = int(_env("DENSE_TOP_N", "20"))
    rrf_k: int = int(_env("RRF_K", "60"))
    lexical_dominance_ratio: float = float(_env("LEXICAL_DOMINANCE_RATIO", "2.0"))
    bm25_weight: float = float(_env("BM25_WEIGHT", "1.0"))
    dense_weight: float = float(_env("DENSE_WEIGHT", "1.0"))
    final_top_k: int = int(_env("FINAL_TOP_K", "5"))
    min_dense_score: float = float(_env("MIN_DENSE_SCORE", "0.27"))
    # Gate de relevancia: alcanza con una señal. Calibrado con el golden dataset: las preguntas fuera de
    # tema tienen BM25 = 0 y coseno ≤ 0.24; las preguntas cortas en dominio ("¿Qué es SageMaker?") tienen
    # coseno 0.18–0.30 pero BM25 > 2.
    min_bm25_score: float = float(_env("MIN_BM25_SCORE", "2.0"))

    # --- LLM ---
    # LLM_PROVIDER: auto | oss | anthropic. "auto" usa el modelo open source si hay LLM_API_KEY / GROQ_API_KEY,
    # Claude si hay ANTHROPIC_API_KEY, y si no hay credenciales, modo extractivo.
    llm_provider: str = _env("LLM_PROVIDER", "auto").lower()

    # Open source vía endpoint compatible con OpenAI (por defecto Groq; también vLLM / TGI / Ollama en la VNet).
    oss_base_url: str = _env("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    oss_generation_model: str = _env("OSS_GENERATION_MODEL", "openai/gpt-oss-120b")
    oss_intent_model: str = _env("OSS_INTENT_MODEL", "openai/gpt-oss-20b")
    oss_reasoning_effort: str = _env("OSS_REASONING_EFFORT", "low")
    oss_max_tokens: int = int(_env("OSS_MAX_TOKENS", "2048"))

    # Claude vía API de Anthropic.
    generation_model: str = _env("GENERATION_MODEL", "claude-opus-5-5")
    intent_model: str = _env("INTENT_MODEL", "claude-opus-5-5")
    generation_effort: str = _env("GENERATION_EFFORT", "low")
    intent_effort: str = _env("INTENT_EFFORT", "low")
    generation_max_tokens: int = int(_env("GENERATION_MAX_TOKENS", "8000"))
    enable_refusal_fallbacks: bool = _env("ENABLE_REFUSAL_FALLBACKS", "true").lower() == "true"
    llm_timeout_s: float = float(_env("LLM_TIMEOUT_S", "45"))

    # --- Cache ---
    cache_ttl_s: int = int(_env("CACHE_TTL_S", str(24 * 3600)))
    cache_max_items: int = int(_env("CACHE_MAX_ITEMS", "512"))
    semantic_cache_threshold: float = float(_env("SEMANTIC_CACHE_THRESHOLD", "0.93"))
    redis_url: str | None = os.getenv("REDIS_URL")

    # --- Persistencia de metadata de conversación ---
    database_url: str | None = os.getenv("DATABASE_URL")

    # --- Protección del demo público ---
    max_question_chars: int = int(_env("MAX_QUESTION_CHARS", "800"))
    rate_limit_per_window: int = int(_env("RATE_LIMIT_PER_WINDOW", "20"))
    rate_limit_window_s: int = int(_env("RATE_LIMIT_WINDOW_S", "600"))
    history_turns: int = int(_env("HISTORY_TURNS", "6"))

    hr_contact: str = _env("HR_CONTACT", "Recursos Humanos (canal #rrhh-certificaciones)")
    allowed_origins: list[str] = field(
        default_factory=lambda: [o for o in _env("ALLOWED_ORIGINS", "*").split(",") if o]
    )


settings = Settings()
