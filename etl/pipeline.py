"""Pipeline ETL semanal de guías de certificación: extract → detect changes → transform → validate → load → notify.

Diseño (ver diagrams/png/05_etl_semanal.png):
  * Incremental: compara sha256 de cada fuente contra el manifest del índice vigente; si nada cambió,
    termina sin reindexar (una semana sin cambios cuesta segundos).
  * Idempotente: index_version = fecha + hash del contenido de los chunks.
  * Validación antes de publicar: esquema, tamaños, duplicados, normas de vectores, drift y smoke eval
    de retrieval con el golden dataset (sin LLM).
  * Publicación atómica (blue/green): el índice se construye en un directorio de staging y se promueve
    con un rename atómico; el anterior queda como `index_prev` para rollback.
    En producción el equivalente es upsert en un índice nuevo de la vector DB + swap de alias.
  * Si falla: los insumos van a cuarentena y el índice vigente no se toca.
  * La cache de respuestas se invalida sola: su clave incluye index_version.

Uso:
  python -m etl.pipeline                 # run semanal (incremental)
  python -m etl.pipeline --force         # reindexa aunque no haya cambios
  python -m etl.pipeline --dry-run       # construye y valida en staging, no publica
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import logging
import os
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import ingest  # noqa: E402
from rag.config import settings  # noqa: E402

log = logging.getLogger("etl")
SOURCES_PATH = Path(__file__).with_name("sources.yaml")
LANDING = ROOT / "data" / "landing"
QUARANTINE = ROOT / "data" / "quarantine"
RUNS = ROOT / "data" / "etl_runs"


class ValidationError(Exception):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- EXTRACT
def extract(cfg: dict, run_id: str) -> list[Path]:
    """Copia cada fuente a la landing zone inmutable raw/{fecha}/ y devuelve los archivos."""
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dest = LANDING / "raw" / day
    dest.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for src in cfg["sources"]:
        if not src.get("enabled", True):
            continue
        if src["type"] == "local":
            base = ROOT / src["path"]
            for f in sorted(base.iterdir()):
                if f.is_file() and fnmatch.fnmatch(f.name, src.get("pattern", "*.pdf")):
                    target = dest / f.name
                    shutil.copyfile(f, target)
                    files.append(target)
        elif src["type"] == "url":
            import httpx

            for url in src["urls"]:
                target = dest / url.rsplit("/", 1)[-1]
                r = httpx.get(url, timeout=60, follow_redirects=True)
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    raise ValidationError(f"{url} no devolvió un PDF")
                target.write_bytes(r.content)
                files.append(target)
    log.info("extract: %d archivos en %s", len(files), dest)
    return files


def detect_changes(files: list[Path], current_manifest: dict | None) -> dict:
    current = {s["file"]: s["sha256"] for s in (current_manifest or {}).get("sources", [])}
    incoming = {f.name: sha256(f) for f in files}
    return {
        "added": sorted(n for n in incoming if n not in current),
        "modified": sorted(n for n in incoming if n in current and current[n] != incoming[n]),
        "removed": sorted(n for n in current if n not in incoming),
        "unchanged": sorted(n for n in incoming if current.get(n) == incoming[n]),
    }


# ----------------------------------------------------------------------------- TRANSFORM + LOAD (staging)
def transform(files: list[Path], cfg: dict, staging: Path) -> dict:
    ingest.DOC_CATALOG.update(cfg.get("catalog", {}))
    return ingest.build_index(files, staging, verbose=True)


# ----------------------------------------------------------------------------- VALIDATE
def validate(staging: Path, cfg: dict, current_dir: Path) -> dict:
    v = cfg["validation"]
    chunks = json.loads((staging / "chunks.json").read_text(encoding="utf-8"))
    parents = json.loads((staging / "parents.json").read_text(encoding="utf-8"))
    emb = np.load(staging / "embeddings.npy")
    report: dict = {}

    # 1) calidad de datos
    required = {"id", "doc_id", "text", "breadcrumb", "pages", "parent_id", "content_hash"}
    for c in chunks:
        missing = required - c.keys()
        if missing:
            raise ValidationError(f"chunk {c.get('id')} sin campos {missing}")
        if not c["text"].strip():
            raise ValidationError(f"chunk vacío: {c['id']}")
        if c["words"] > v["max_chunk_words"]:
            raise ValidationError(f"chunk {c['id']} demasiado largo ({c['words']} palabras)")
        if c["parent_id"] not in parents:
            raise ValidationError(f"chunk {c['id']} con padre inexistente")
    hashes = [c["content_hash"] for c in chunks]
    if len(hashes) != len(set(hashes)):
        raise ValidationError("chunks duplicados (content_hash repetido)")
    per_doc: dict[str, int] = {}
    for c in chunks:
        per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
    if thin := [d for d, n in per_doc.items() if n < v["min_chunks_per_doc"]]:
        raise ValidationError(f"documentos con muy pocos chunks (¿PDF escaneado sin OCR?): {thin}")
    if emb.shape != (len(chunks), 384) or not np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-3):
        raise ValidationError(f"embeddings inválidos: shape={emb.shape}")
    report["chunks"], report["docs"] = len(chunks), per_doc

    # 2) drift contra la versión vigente
    if (current_dir / "chunks.json").exists():
        old = {c["content_hash"] for c in json.loads((current_dir / "chunks.json").read_text(encoding="utf-8"))}
        new = set(hashes)
        drift = len(old ^ new) / max(len(old | new), 1)
        report["drift"] = round(drift, 3)
        if drift > v["max_drift_ratio"]:
            report["needs_review"] = True
            log.warning("drift %.0f%% > %.0f%%: se publica pero se pide revisión humana", drift * 100, v["max_drift_ratio"] * 100)

    # 3) smoke eval de retrieval con el golden dataset (sin LLM)
    from eval.common import ids_of, load_golden
    from rag.embeddings import get_embedder
    from rag.retrieval import HybridIndex

    idx, embedder = HybridIndex.load(staging), get_embedder()
    known = {c["id"] for c in chunks}
    cases = [g for g in load_golden() if g["expected_chunks"] and set(g["expected_chunks"]) <= known]
    hits = 0
    for g in cases:
        res, _ = idx.hybrid_search(g["question"], embedder.embed_query(g["question"]))
        hits += any(e in ids_of([r.to_dict() for r in res]) for e in g["expected_chunks"])
    hit_rate = hits / len(cases) if cases else 1.0
    report["retrieval_hit_at_5"] = round(hit_rate, 3)
    if hit_rate < v["retrieval_hit_at_5"]:
        raise ValidationError(f"hit@5={hit_rate:.2f} < {v['retrieval_hit_at_5']}")
    return report


# ----------------------------------------------------------------------------- PUBLISH
def publish(staging: Path, current_dir: Path) -> None:
    """Swap blue/green: current → index_prev, staging → current (renames atómicos en el mismo FS)."""
    prev = current_dir.with_name(current_dir.name + "_prev")
    if prev.exists():
        shutil.rmtree(prev)
    if current_dir.exists():
        os.replace(current_dir, prev)
    os.replace(staging, current_dir)


def notify(summary: dict) -> None:
    hook = os.getenv("ETL_WEBHOOK_URL")  # Teams / Slack incoming webhook
    text = f"ETL certificaciones · {summary['status']} · {summary.get('index_version', '-')} · {summary.get('changes')}"
    log.info(text)
    if hook:
        import httpx

        httpx.post(hook, json={"text": text}, timeout=10)


# ----------------------------------------------------------------------------- RUN
def run(force: bool = False, dry_run: bool = False) -> dict:
    cfg = yaml.safe_load(SOURCES_PATH.read_text(encoding="utf-8"))
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    current_dir = Path(settings.index_dir)
    current_manifest = json.loads((current_dir / "manifest.json").read_text()) if (current_dir / "manifest.json").exists() else None
    summary: dict = {"run_id": run_id, "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    staging = current_dir.with_name(f"index_staging_{run_id}")
    files: list[Path] = []
    try:
        files = extract(cfg, run_id)
        changes = detect_changes(files, current_manifest)
        summary["changes"] = {k: v for k, v in changes.items() if v and k != "unchanged"} or "sin cambios"
        if not force and not (changes["added"] or changes["modified"] or changes["removed"]):
            summary.update(status="up_to_date", index_version=(current_manifest or {}).get("index_version"))
            return summary
        manifest = transform(files, cfg, staging)
        summary["validation"] = validate(staging, cfg, current_dir)
        summary["index_version"] = manifest["index_version"]
        if dry_run:
            summary["status"] = "validated_dry_run"
            shutil.rmtree(staging, ignore_errors=True)
        else:
            publish(staging, current_dir)
            summary["status"] = "published"
    except Exception as e:  # noqa: BLE001
        summary.update(status="failed", error=f"{type(e).__name__}: {e}")
        q = QUARANTINE / run_id
        q.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copyfile(f, q / f.name)
        shutil.rmtree(staging, ignore_errors=True)
        log.error("ETL fallido, insumos en cuarentena (%s); el índice vigente no se modificó", q)
    finally:
        summary["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        RUNS.mkdir(parents=True, exist_ok=True)
        (RUNS / f"{run_id}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        notify(summary)
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary-out", type=Path, help="escribe el resumen del run en este archivo JSON")
    args = ap.parse_args()
    summary = run(force=args.force, dry_run=args.dry_run)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.summary_out:
        args.summary_out.write_text(text, encoding="utf-8")
    return 1 if summary["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
