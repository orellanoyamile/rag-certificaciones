import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Los tests corren siempre en modo offline: sin LLM, sin Redis, sin Postgres (y sin leer .env).
os.environ["RAG_LOAD_DOTENV"] = "0"
for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "LLM_FORCE_ENABLE", "LLM_API_KEY", "GROQ_API_KEY", "REDIS_URL", "DATABASE_URL"):
    os.environ.pop(var, None)
