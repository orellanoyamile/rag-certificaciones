# Guion del video (≤ 10 min)

| Min | Qué mostrar | Mensaje clave |
|---|---|---|
| 0:00–0:45 | Landing en Vercel | El problema: los empleados le preguntan a RR.HH. por certificaciones; Certia responde con la guía oficial y cita la fuente. |
| 0:45–2:00 | Diagrama 01 (funcional) | Tres bloques: preparación del conocimiento (ETL + chunking), atención de consultas y mejora continua. |
| 2:00–3:15 | Notebook §1–2 | Por qué chunking estructural padre-hijo: estructura del PDF, breadcrumb, tabla atómica (mostrar el chunk de la tabla). |
| 3:15–4:15 | Notebook §4 (tabla BM25 / denso / RRF) | Híbrido: "DeepRacer" lo encuentra BM25, las paráfrasis las encuentra el denso; RRF + refuerzo léxico; gate de relevancia. |
| 4:15–5:15 | Diagrama 02 + grafo LangGraph | Nodos: guardrails, cache L1/L2, intención con structured outputs, retrieval, generación con citas. LLM open source gpt-oss (120b/20b) y por qué; Claude como opción paga. |
| 5:15–7:00 | Demo en vivo en el chat | 1) "¿Cuál es el puntaje mínimo?" → 750 [cita]. 2) "¿y cuántas preguntas tiene?" (seguimiento). 3) "¿Entra DeepRacer?". 4) "¿Cuánto cuesta el examen?" → abstención / RR.HH. 5) Prompt injection → bloqueado. 6) Repetir una pregunta → cache hit. Abrir la traza. |
| 7:00–8:00 | Diagrama 03 (IAD) | VNet, Private Endpoints, egreso único al LLM con allowlist, observabilidad y auditoría; equivalencias Azure/AWS/GCP. |
| 8:00–9:00 | Diagrama 04 + `eval/` | Golden dataset (alto riesgo), retrieval eval en PR, gates RAGAS antes de UAT y PRD, aprobación manual. |
| 9:00–9:45 | Diagrama 05 | ETL semanal incremental, validación, blue/green, invalidación de cache. |
| 9:45–10:00 | Cierre | Extras y próximos pasos: reranker, multi-guía, Teams, plan de estudio. |
