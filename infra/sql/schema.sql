-- Metadata de conversaciones del agente (PostgreSQL 15+). Usado por rag/store.py cuando DATABASE_URL está definido.
-- Las preguntas se guardan con PII redactada (rag/guardrails.py). Retención sugerida: 180 días (job de purga).

CREATE TABLE IF NOT EXISTS conversations (
    session_id        TEXT PRIMARY KEY,
    user_id_hash      TEXT,                          -- sha256 del oid del IdP (sin datos personales en claro)
    channel           TEXT        NOT NULL DEFAULT 'web',   -- web | teams
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_activity_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS turns (
    turn_id            UUID PRIMARY KEY,
    session_id         TEXT        NOT NULL REFERENCES conversations(session_id) ON DELETE CASCADE,
    question_redacted  TEXT        NOT NULL,
    standalone_query   TEXT,
    intent             TEXT,                          -- consulta_certificacion | saludo | gestion_rrhh | fuera_de_alcance
    answer             TEXT,
    citations          JSONB       NOT NULL DEFAULT '[]',
    retrieved          JSONB       NOT NULL DEFAULT '[]',  -- ids, scores BM25 / denso / RRF
    cache_hit          TEXT,                          -- NULL | exact | semantic (0.95)
    model              TEXT,
    index_version      TEXT,
    latency_ms         INTEGER,
    node_timings       JSONB       NOT NULL DEFAULT '{}',
    usage              JSONB       NOT NULL DEFAULT '{}',  -- tokens de entrada / salida / cache
    guardrail_flags    TEXT[]      NOT NULL DEFAULT '{}',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS turns_session_idx  ON turns (session_id, created_at);
CREATE INDEX IF NOT EXISTS turns_created_idx  ON turns (created_at DESC);
CREATE INDEX IF NOT EXISTS turns_intent_idx   ON turns (intent);
CREATE INDEX IF NOT EXISTS turns_index_v_idx  ON turns (index_version);

CREATE TABLE IF NOT EXISTS feedback (
    id          BIGSERIAL PRIMARY KEY,
    turn_id     UUID        NOT NULL REFERENCES turns(turn_id) ON DELETE CASCADE,
    rating      SMALLINT    NOT NULL CHECK (rating IN (-1, 1)),
    comment     TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS feedback_turn_idx ON feedback (turn_id);

-- Resultados de evaluación (RAGAS offline en CI/CD y online por muestreo) para dashboards de calidad.
CREATE TABLE IF NOT EXISTS evaluations (
    id             BIGSERIAL PRIMARY KEY,
    run_id         TEXT        NOT NULL,
    environment    TEXT        NOT NULL,               -- dev | uat | prd
    kind           TEXT        NOT NULL,               -- gate_uat | gate_prd | online_sample
    turn_id        UUID        REFERENCES turns(turn_id) ON DELETE SET NULL,
    case_id        TEXT,                               -- id del golden dataset
    metrics        JSONB       NOT NULL,
    index_version  TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Vista para el dashboard: calidad percibida por versión de índice.
CREATE OR REPLACE VIEW feedback_by_index AS
SELECT t.index_version,
       count(*)                                   AS votos,
       avg(CASE WHEN f.rating = 1 THEN 1.0 ELSE 0 END) AS ratio_positivo
FROM feedback f JOIN turns t USING (turn_id)
GROUP BY t.index_version;
