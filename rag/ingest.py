"""Construcción de artefactos del índice: parse -> chunk -> embed -> persistir (versionado).

Se usa desde el pipeline ETL (`etl/pipeline.py`), desde la notebook y desde CI.
Artefactos (equivalentes locales de lo que en producción va a object storage + vector DB):
  artifacts/index/chunks.json      chunks hijos con metadata (en prod: blob storage + vector DB)
  artifacts/index/parents.json     secciones padre para small-to-big
  artifacts/index/embeddings.npy   matriz [n_chunks x 384] normalizada (en prod: vector DB)
  artifacts/index/manifest.json    versión, hashes de fuente, modelo, parámetros de chunking
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .chunking import Chunk, chunk_document, describe, slugify
from .config import settings
from .embeddings import get_embedder
from .pdf_parser import parse_pdf

# Metadata de negocio por documento (en prod vendría de un catálogo / SharePoint / CMS).
DOC_CATALOG = {
    "aws-ml-specialty-mls-c01.pdf": {
        "doc_id": "mls-c01",
        "certification": "AWS Certified Machine Learning - Specialty",
        "exam_code": "MLS-C01",
        "provider": "AWS",
        "guide_version": "2.1",
        "language": "es",
    }
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_index(pdf_paths: list[Path] | None = None, out_dir: Path | None = None, verbose: bool = True) -> dict:
    pdf_paths = pdf_paths or sorted(settings.raw_dir.glob("*.pdf"))
    out_dir = Path(out_dir or settings.index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_chunks: list[Chunk] = []
    all_parents: dict[str, dict] = {}
    sources = []
    for pdf in pdf_paths:
        meta = DOC_CATALOG.get(pdf.name, {"doc_id": slugify(pdf.stem)})
        parsed = parse_pdf(pdf)
        chunks, parents = chunk_document(parsed, meta["doc_id"], extra_metadata=meta)
        all_chunks.extend(chunks)
        all_parents.update(parents)
        sources.append({"file": pdf.name, "sha256": file_sha256(pdf), "pages": parsed.pages, "title": parsed.title, **meta})
        if verbose:
            print(f"[ingest] {pdf.name}: {parsed.pages} páginas, {len(parsed.elements)} elementos -> {describe(chunks)}")

    embedder = get_embedder()
    vectors = embedder.embed([c.index_text for c in all_chunks])

    content_fingerprint = hashlib.sha256("".join(c.content_hash for c in all_chunks).encode()).hexdigest()[:12]
    manifest = {
        "index_version": f"{datetime.now(timezone.utc):%Y%m%d}-{content_fingerprint}",
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": settings.embedding_model_name,
        "embedding_dim": int(vectors.shape[1]),
        "chunking": {
            "strategy": "structure-aware hierarchical (parent-child) + contextual headers",
            "max_words": settings.chunk_max_words,
            "min_words": settings.chunk_min_words,
        },
        "n_chunks": len(all_chunks),
        "n_parents": len(all_parents),
        "sources": sources,
    }
    (out_dir / "chunks.json").write_text(json.dumps([c.to_dict() for c in all_chunks], ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "parents.json").write_text(json.dumps(all_parents, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(out_dir / "embeddings.npy", vectors)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    if verbose:
        shown = out_dir.relative_to(settings.index_dir.parent.parent) if out_dir.is_relative_to(settings.index_dir.parent.parent) else out_dir
        print(f"[ingest] índice {manifest['index_version']} -> {shown}")
    return manifest


if __name__ == "__main__":
    build_index()
