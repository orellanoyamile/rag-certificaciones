# Certia · Agente RAG para certificaciones

Agente conversacional (LangGraph + LLM open source gpt-oss, con Claude como opción) que responde preguntas de empleados sobre guías de certificación usando **búsqueda híbrida BM25 + semántica** y **chunking estructural jerárquico**, con citas de sección y página.

- 🚀 **Demo en vivo:** https://rag-certificaciones.vercel.app/#start
- 📄 Documento de la solución: [`docs/documento_solucion.md`](docs/documento_solucion.md)
- 📓 Notebook con `responder(pregunta)`: [`notebooks/rag_certificaciones.ipynb`](notebooks/rag_certificaciones.ipynb)
- 🗺️ Diagramas: [`diagrams/png/`](diagrams/png) (funcional, técnico-funcional, IAD, CI/CD, ETL)
- 🎬 Guion del video: [`docs/guion_video.md`](docs/guion_video.md)

## Estructura

```
rag/            núcleo: parser PDF, chunking, embeddings ONNX, retrieval híbrido, cache, guardrails, LLM, grafo LangGraph
api/index.py    FastAPI (Vercel): /api/chat, /api/feedback, /api/health, /api/metrics
public/         frontend (landing + chat + visor de diagramas)
etl/            pipeline ETL semanal incremental (extract → validate → blue/green)
eval/           golden dataset, retrieval eval (PR), RAGAS (gates UAT/PRD), umbrales
tests/          pytest offline (sin LLM)
infra/sql/      esquema PostgreSQL de conversaciones, turnos, feedback y evaluaciones
.github/        CI, CD dev→uat→prd con gates RAGAS, ETL semanal
diagrams/       fuentes HTML de los diagramas + render a PNG (./render.sh)
artifacts/      índice versionado (+ modelo de embeddings, descargado)
```

## Correr en local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/fetch_embedding_model.py   # modelo OSS de embeddings (113 MB)
python -m rag.ingest                       # construye el índice
export GROQ_API_KEY=...                    # gpt-oss vía Groq (sin credenciales: modo extractivo)
python scripts/serve_local.py              # http://localhost:8000
```

```python
from rag.agent import responder
responder("¿Cuál es el puntaje mínimo para aprobar el examen MLS-C01?")
```

## Calidad

```bash
pytest -q                                   # 22 tests offline
python -m eval.retrieval_eval               # hit@5 / MRR / routing (gate de PR)
python -m eval.run_ragas --gate uat         # RAGAS con gpt-oss como juez (requiere GROQ_API_KEY)
python -m etl.pipeline --dry-run --force    # ETL completo sin publicar
```

## Deploy (Vercel)

Preset FastAPI (`[tool.vercel] entrypoint = "api.index:app"`); `public/` se sirve desde la CDN.

```bash
npx vercel@latest login
npx vercel@latest env add GROQ_API_KEY production
npx vercel@latest deploy --prod --archive=tgz   # el modelo de embeddings (113 MB) supera el límite de 100 MB por archivo
```

Variables opcionales: `LLM_PROVIDER` (auto | oss | anthropic), `LLM_BASE_URL`, `OSS_GENERATION_MODEL`, `OSS_INTENT_MODEL`, `ANTHROPIC_API_KEY`, `GENERATION_MODEL`, `INTENT_MODEL`, `ENABLE_REFUSAL_FALLBACKS`, `REDIS_URL`, `DATABASE_URL`, `EVAL_TOKEN`, `MIN_DENSE_SCORE`, `MIN_BM25_SCORE`.
