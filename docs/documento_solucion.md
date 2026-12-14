# Certia: agente RAG para consultas sobre certificaciones

**Documento breve de la solución.** Desafío técnico: asistente de IA para empleados que preparan certificaciones. Documento de ejemplo: guía del examen *AWS Certified Machine Learning – Specialty (MLS-C01)*, en español.

---

## 1. Problema y enfoque

Los empleados le preguntan a RR.HH. por el contenido de las certificaciones: temas, peso de cada dominio, puntaje para aprobar, formato, servicios en alcance. Las respuestas están en guías PDF de varias páginas.
**Certia** es un agente conversacional que responde **solo con lo que dicen las guías**, cita sección y página, y deriva a RR.HH. lo que no le corresponde (reintegros, vouchers, licencias).

| Pieza | Elección |
|---|---|
| Orquestación | **LangGraph** (`StateGraph` con 11 nodos y ruteo condicional) |
| Retrieval | **Híbrido BM25 + semántico** fusionado con **RRF**, *small-to-big* y gate de relevancia |
| Chunking | **Estructural jerárquico (padre-hijo)** con encabezados contextuales y tablas atómicas |
| Embeddings (OSS) | `paraphrase-multilingual-MiniLM-L12-v2`, int8 ONNX (384 d, CPU, sin PyTorch) |
| LLM | **Open source: gpt-oss-120b** (respuesta) + **gpt-oss-20b** (intención), vía Groq con API compatible con OpenAI. Claude, opcional |
| Cache | 2 niveles: exacta (L1) + semántica (L2, coseno ≥ 0.93); Redis en producción |
| Metadata de conversaciones | PostgreSQL (`infra/sql/schema.sql`); en la demo, en memoria |
| Evaluación | Golden dataset (24 casos, 10 de alto riesgo) + **RAGAS** como quality gate en CI/CD |
| Deploy demo | **Vercel**: frontend estático en CDN + función Python (FastAPI) |

Diagramas (PNG, en `diagrams/png/` y en el frontend): **01** funcional · **02** técnico-funcional · **03** IAD · **04** CI/CD · **05** ETL semanal.

---

## 2. Chunking: por qué este mecanismo

La guía tiene una estructura muy marcada:
- títulos de 20 pt
- secciones en negrita
- dominios → tareas numeradas (`1.1`…`4.4`)
- viñetas de dos niveles
- una tabla de ponderaciones
- encabezados y pies repetidos en cada página

Un chunking de tamaño fijo cortaría listas al medio y mezclaría dominios. Las viñetas sueltas ("Kinesis", "Glue") quedarían sin contexto.

1. **Parseo layout-aware** (PyMuPDF): cada línea se clasifica por tipografía, tamaño, negrita y sangría en `heading` (nivel 1–3), `paragraph`, `bullet` (nivel 1–2) o `table`. Se eliminan encabezados y pies, y se reconstruyen títulos de varias líneas.
2. **Un chunk por sección hoja**: nunca cruza dominios ni tareas. Las listas no se cortan; si superan 180 palabras se parten entre ítems y repiten la oración introductoria (*overlap semántico* en lugar de N tokens).
3. **Encabezado contextual (breadcrumb)** antepuesto al texto indexado: `Guía MLS-C01 > Contenido del examen > Dominio 3: modelado > 3.2 Seleccionar los modelos…`.
4. **Tablas atómicas** en Markdown, más una oración en lenguaje natural por fila para que BM25 y el modelo denso las "lean".
5. **Padre-hijo (small-to-big)**: se busca con chunks chicos (precisión). Si aparecen ≥ 2 hermanos, se entrega la sección padre completa (contexto).

Resultado: **27 chunks** (16–202 palabras, mediana 53), **14 secciones padre** y **1 tabla**, cada uno con páginas y metadata (`exam_code`, `provider`, `guide_version`) para filtrar cuando haya más guías.

---

## 3. Flujo del agente (LangGraph)

```
guardrails → exact_cache (L1) → detect_intent ─┬─ saludo / RR.HH. / fuera de alcance → direct_reply
                                               └─ consulta → semantic_cache (L2) → retrieve ─┬─ generate → cache_write
                                                                                             └─ no_context
                                                                              → finalize (métricas + log de conversación)
```

- **Guardrails**: límite de longitud, detección de *prompt injection* y redacción de PII (email, DNI, CUIL, teléfono) antes de loguear o enviar al LLM.
- **Detección de intención** (gpt-oss-20b, *structured outputs* con JSON Schema). Clasifica en `consulta_certificacion`, `saludo`, `gestion_rrhh` o `fuera_de_alcance`, y **reescribe la consulta** usando el historial ("¿y el dominio 2?").
- **Búsqueda híbrida**: BM25 (español con stemming Snowball, sin tildes, stopwords ES/EN) más coseno sobre embeddings, combinados con RRF (k = 60, top-20 + 20 → top-5):
  - **Refuerzo léxico**: si el top-1 de BM25 duplica al segundo (p. ej. "DeepRacer", un nombre que el modelo denso no distingue), suma un primer puesto extra.
  - **Gate de relevancia**: sin coseno ≥ 0.27 ni BM25 ≥ 2, no se genera respuesta. Está calibrado con el golden dataset: las preguntas fuera de tema tienen BM25 = 0.
- **Generación**: gpt-oss-120b responde solo con las fuentes y cita `[n]`. El frontend muestra cada cita como un chip con sección y página.
- **Cache**: la clave incluye `index_version`, así que cuando el ETL publica un índice nuevo las respuestas viejas dejan de usarse solas.

---

## 4. LLM: elección y justificación

**Se usa un modelo open source.** No hay API key de un LLM pago disponible, así que el agente corre con **gpt-oss** de OpenAI, un modelo open-weight con licencia **Apache 2.0**:
- **`openai/gpt-oss-120b`** redacta las respuestas.
- **`openai/gpt-oss-20b`** clasifica la intención y reescribe la consulta.
- Los dos se sirven a través de **Groq** (plan gratuito) con una API compatible con OpenAI.

**Por qué gpt-oss:**
- **Calidad y fidelidad**: es la familia open-weight más fuerte disponible en un proveedor gratuito y de baja latencia. Sigue bien instrucciones largas ("respondé solo con las fuentes y citá [n]") y funciona bien en español.
- **Structured outputs estrictos** (`response_format: json_schema, strict`): el router de intención devuelve siempre JSON válido contra el mismo esquema, así que el grafo no cambia respecto de un modelo pago.
- **Razonamiento configurable** (`reasoning_effort=low`): mantiene la latencia y los tokens bajos y el razonamiento no se mezcla con la respuesta.
- **Dos modelos en lugar de uno**: el 20b es más rápido para la tarea simple (clasificar). Además, los límites del plan gratuito son por modelo, así que repartir las dos llamadas duplica la capacidad de la demo.
- **Portabilidad**: el cliente (`rag/llm.py`, `OpenAICompatLLM`) solo necesita `/chat/completions`. El mismo código apunta a **vLLM/TGI en una GPU dentro de la VNet** (producción sin que los datos salgan de la red), a Ollama en local o a Hugging Face Inference Providers. Se cambia `LLM_BASE_URL` y `OSS_*_MODEL`.
- **Resiliencia**:
  - Reintentos con backoff ante 429/5xx (límites del plan gratuito).
  - Si el servidor no acepta un parámetro opcional, se reintenta sin él.
  - Si falla el router, el grafo cae a una heurística.
  - Sin credenciales, el agente pasa a **modo extractivo**: devuelve los fragmentos citados y nunca queda caído.

**Claude como alternativa paga (ya implementada):** con `ANTHROPIC_API_KEY` y `LLM_PROVIDER=anthropic`, el mismo grafo usa `claude-opus-5-5` con structured outputs, prompt caching y refusal fallbacks del lado del servidor. Es la opción recomendada si la organización acepta un LLM pago, porque minimiza el riesgo de inventar cifras.

**Límites del plan gratuito:** Groq limita requests y tokens por minuto y por día para cada modelo. Para una demo alcanza, sobre todo con la cache de respuestas. Si se superan, el agente reintenta y, como último recurso, responde en modo extractivo.

### Modelos open source del RAG

| Componente | Modelo OSS | Por qué |
|---|---|---|
| LLM (usado) | `openai/gpt-oss-120b` + `openai/gpt-oss-20b` | Apache 2.0, structured outputs, buen español, servido gratis y rápido en Groq |
| Embeddings (usado) | `paraphrase-multilingual-MiniLM-L12-v2` int8 | Multilingüe, 118 MB, CPU; entra en una función serverless |
| Embeddings (prod) | `BAAI/bge-m3` o `intfloat/multilingual-e5-large` | Mejor recall multilingüe; bge-m3 además da vectores *sparse* para híbrido nativo |
| Reranker (prod) | `BAAI/bge-reranker-v2-m3` | Cross-encoder multilingüe sobre el top-20, antes del top-5 |
| LLM self-hosted (prod) | gpt-oss-120b en vLLM (1 GPU de 80 GB) o la familia Qwen | Sin egreso de datos; mismo cliente compatible con OpenAI |

---

## 5. Evaluación de calidad

- **Golden dataset** (`eval/golden_dataset.jsonl`): 24 casos con pregunta, respuesta de referencia, chunks esperados, riesgo y chequeos deterministas (`must_contain`, abstención, bloqueo). Los **10 casos de alto riesgo** cubren:
  - puntaje para aprobar (750)
  - 50 + 15 preguntas
  - pesos de los dominios
  - modelo compensatorio
  - penalización
  - servicios fuera de alcance
  - abstención ante precio y reserva
  - prompt injection
  - idiomas
- **En cada PR, sin LLM** (`eval/retrieval_eval.py`): hit@5 = **0.947** y MRR = **0.807** sobre 19 consultas con chunks esperados, y routing correcto en **24/24** casos (modo offline).
  - Falla conocida, documentada como caso de mejora: la consulta "servicios de ML en alcance" recupera la tarea 4.2 en lugar de la lista del apéndice. Un reranker la resolvería.
- **Antes de UAT y PRD** (`eval/run_ragas.py`): RAGAS 0.4 mide `faithfulness`, `answer_relevancy`, `context_precision` y `context_recall`, con gpt-oss-120b como juez (o Claude, si se configura) y las mismas embeddings OSS del agente. Los umbrales (`eval/thresholds.yaml`) se endurecen para PRD: faithfulness ≥ 0.95 y **100 % de los casos de alto riesgo**, sin regresión mayor a 2 puntos contra producción.
- **En producción**: feedback 👍/👎 por turno y evaluación online por muestreo. Los fallos se convierten en casos nuevos del golden dataset.

---

## 6. CI/CD (dev → uat → prd)

`ci.yml` corre en cada PR:
- ruff
- pytest (22 tests offline)
- gitleaks, pip-audit y bandit
- build del índice
- eval de retrieval con gate

`cd.yml` despliega siempre el **mismo commit** y exige un gate para cada promoción:
1. `develop` → deploy **DEV** → smoke tests → **gate RAGAS** (umbrales UAT, dataset completo).
2. `release/*` → deploy **UAT** → **gate RAGAS** (umbrales PRD + 100 % de alto riesgo).
3. tag `v*` → **aprobación manual** (GitHub Environment `prd` con *required reviewers*: RR.HH. + líder técnico) → deploy **PRD** → verificación post-deploy con rollback automático.

Para evaluar ambientes desplegados, la API devuelve los contextos recuperados y saltea la cache solo si el request trae `x-eval-token` (comparación en tiempo constante).

---

## 7. Infraestructura (IAD, agnóstica a la nube)

El diagrama 03 muestra cada componente con su equivalente en Azure, AWS y GCP:
- **Entrada**: IdP corporativo (OIDC), luego DNS/CDN/WAF, Web App estática y API Gateway (JWT, rate limit).
- **Cómputo**: Function App del agente con **VNet integration** e identidad gestionada.
- **Datos**: Vector DB, PostgreSQL, Redis, Blob Storage y Key Vault, todos detrás de **Private Endpoints** (sin acceso público).
- **Egreso**: la única salida a internet es la API del LLM, vía NAT + firewall con allowlist de FQDN. Con gpt-oss self-hosted en vLLM dentro de la VNet, no hay egreso.
- **Embeddings**: endpoint de embeddings OSS dentro de la red.
- **Observabilidad**: OpenTelemetry, observabilidad de LLM (Langfuse/LangSmith) y auditoría inmutable en un SIEM.
- **Continuidad**: DR con región secundaria.

**La demo en Vercel** reemplaza Vector DB, Redis y PostgreSQL por artefactos en memoria. Las interfaces (`get_cache()`, `get_store()`, `HybridIndex`) ya tienen implementaciones para Redis (`REDIS_URL`) y PostgreSQL (`DATABASE_URL`).

---

## 8. ETL semanal (propuesta + implementación)

El pipeline está en `etl/pipeline.py` y lo dispara `.github/workflows/etl-weekly.yml` (cron los lunes a las 06:00 ART, más disparo manual o por evento). Sigue estos pasos: extract → detect changes → transform → validate → load → notify.
- **Incremental**: compara el sha256 de cada fuente contra el manifest. Si nada cambió, termina en segundos (`up_to_date`).
- **Validación antes de publicar**:
  - esquema, tamaños y duplicados
  - norma de los vectores
  - **drift** contra la versión vigente (un cambio > 30 % pide revisión humana)
  - **smoke eval de retrieval** (hit@5 ≥ 0.90)
- **Publicación atómica blue/green**: renombra staging a vigente y deja `index_prev` para rollback. En producción, upsert en un índice nuevo de la vector DB más swap de alias.
- **Si falla**: los insumos van a cuarentena y el índice vigente no se toca.
- **Gobernanza**: un PR automático con el índice nuevo hace que el contenido pase por los mismos gates RAGAS que el código.

---

## 9. Funcionalidades extra del agente

1. **Detección de intención y derivación a RR.HH.** para trámites (reintegros, vouchers, licencias).
2. **Memoria conversacional**: reescribe preguntas de seguimiento.
3. **Citas verificables** con sección y página, como chips en la interfaz.
4. **Abstención**: no inventa precios, fechas ni datos ausentes; gate de relevancia.
5. **Cache semántica de dos niveles**, invalidada por versión de índice.
6. **Guardrails**: prompt injection, redacción de PII y rate limit.
7. **Traza explicable** por turno: intención, consulta reescrita, cache, modelo, tokens, latencia por nodo, chunks con su rank BM25 y denso.
8. **Feedback 👍/👎** que alimenta el golden dataset.
9. **Multilingüe**: preguntas en inglés sobre guías en español.
10. **Multi-documento listo**: metadata por certificación para filtrar.

**Próximos pasos:**
- reranker cross-encoder
- filtros por certificación cuando haya varias guías
- integración con Teams
- plan de estudio personalizado según dominios débiles
- recordatorios de vencimiento de certificaciones

---

## 10. Cómo correrlo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/fetch_embedding_model.py      # modelo OSS (113 MB)
python -m rag.ingest                          # índice
export GROQ_API_KEY=...                       # LLM open source (o ANTHROPIC_API_KEY para Claude)
python scripts/serve_local.py                 # http://localhost:8000
pytest -q && python -m eval.retrieval_eval
```

Notebook: `notebooks/rag_certificaciones.ipynb` (incluye `responder(pregunta) -> str`).
