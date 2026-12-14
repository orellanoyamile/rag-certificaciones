"""Índice y búsqueda híbrida: BM25 (léxico) + embeddings densos (semántico) fusionados con RRF.

¿Por qué híbrida?
  * BM25 es imbatible para términos exactos: "MLS-C01", "750", "Kinesis Firehose", "L1/L2".
  * Lo semántico cubre paráfrasis y cambios de idioma: "¿qué nota necesito para aprobar?" ->
    "La puntuación mínima para aprobar es 750".
  * Reciprocal Rank Fusion (RRF) combina rankings sin calibrar escalas (BM25 no está acotado,
    el coseno sí): score(d) = sum_i w_i / (k + rank_i(d)), k = 60 (Cormack et al., 2009).

En producción el mismo patrón se implementa en la base vectorial (pgvector + tsvector,
OpenSearch/Elastic hybrid query, Qdrant sparse+dense, Azure AI Search hybrid + semantic ranker).
Para el demo serverless el índice (27 chunks) se carga en memoria desde artefactos versionados.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .config import settings
from .text import tokenize


@dataclass
class RetrievedChunk:
    id: str
    text: str
    breadcrumb: str
    pages: list[int]
    parent_id: str | None
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    bm25_score: float = 0.0
    dense_score: float = 0.0
    expanded_from: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "breadcrumb": self.breadcrumb,
            "pages": self.pages,
            "score": round(self.score, 5),
            "bm25_rank": self.bm25_rank,
            "dense_rank": self.dense_rank,
            "bm25_score": round(self.bm25_score, 3),
            "dense_score": round(self.dense_score, 3),
            "expanded_from": self.expanded_from,
            "preview": self.text[:220],
        }


class HybridIndex:
    def __init__(self, chunks: list[dict], parents: dict[str, dict], embeddings: np.ndarray, manifest: dict):
        self.chunks = chunks
        self.parents = parents
        self.embeddings = embeddings.astype(np.float32)
        self.manifest = manifest
        self.version = manifest.get("index_version", "dev")
        self._bm25 = BM25Okapi([tokenize(c["breadcrumb"] + "\n" + c["text"]) for c in chunks], k1=1.4, b=0.6)

    # ------------------------------------------------------------------ persistence
    @classmethod
    def load(cls, index_dir: Path | None = None) -> "HybridIndex":
        index_dir = Path(index_dir or settings.index_dir)
        chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        parents = json.loads((index_dir / "parents.json").read_text(encoding="utf-8"))
        manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
        embeddings = np.load(index_dir / "embeddings.npy")
        return cls(chunks, parents, embeddings, manifest)

    # ------------------------------------------------------------------ search
    def bm25_search(self, query: str, top_n: int) -> list[tuple[int, float]]:
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:top_n]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def dense_search(self, query_vec: np.ndarray, top_n: int) -> list[tuple[int, float]]:
        sims = self.embeddings @ query_vec
        order = np.argsort(-sims)[:top_n]
        return [(int(i), float(sims[i])) for i in order]

    def hybrid_search(
        self,
        query: str,
        query_vec: np.ndarray,
        top_k: int | None = None,
        expand_parents: bool = True,
    ) -> tuple[list[RetrievedChunk], dict]:
        t0 = time.perf_counter()
        top_k = top_k or settings.final_top_k
        lexical = self.bm25_search(query, settings.bm25_top_n)
        dense = self.dense_search(query_vec, settings.dense_top_n)

        fused: dict[int, dict] = {}
        for rank, (i, s) in enumerate(lexical, start=1):
            d = fused.setdefault(i, {"rrf": 0.0})
            d["rrf"] += settings.bm25_weight / (settings.rrf_k + rank)
            d["bm25_rank"], d["bm25_score"] = rank, s
        for rank, (i, s) in enumerate(dense, start=1):
            d = fused.setdefault(i, {"rrf": 0.0})
            d["rrf"] += settings.dense_weight / (settings.rrf_k + rank)
            d["dense_rank"], d["dense_score"] = rank, s
        dense_scores = {i: s for i, s in dense}
        # Refuerzo léxico: el RRF plano diluye una coincidencia exacta muy fuerte (nombre de servicio,
        # código de examen) cuando el modelo denso no la ve. Si el top-1 de BM25 duplica al segundo,
        # se le suma el aporte de un primer puesto adicional.
        if len(lexical) >= 2 and lexical[0][1] >= settings.lexical_dominance_ratio * max(lexical[1][1], 1e-9):
            fused[lexical[0][0]]["rrf"] += settings.bm25_weight / (settings.rrf_k + 1)
            fused[lexical[0][0]]["lexical_boost"] = True

        ranked = sorted(fused.items(), key=lambda kv: -kv[1]["rrf"])[:top_k]
        results = [
            RetrievedChunk(
                id=self.chunks[i]["id"],
                text=self.chunks[i]["text"],
                breadcrumb=self.chunks[i]["breadcrumb"],
                pages=self.chunks[i]["pages"],
                parent_id=self.chunks[i]["parent_id"],
                score=d["rrf"],
                bm25_rank=d.get("bm25_rank"),
                dense_rank=d.get("dense_rank"),
                bm25_score=d.get("bm25_score", 0.0),
                dense_score=dense_scores.get(i, 0.0),
            )
            for i, d in ranked
        ]
        if expand_parents:
            results = self._expand_to_parents(results)

        stats = {
            "bm25_hits": len(lexical),
            "max_dense": round(max((s for _, s in dense), default=0.0), 4),
            "max_bm25": round(max((s for _, s in lexical), default=0.0), 4),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "index_version": self.version,
        }
        return results, stats

    def _expand_to_parents(self, results: list[RetrievedChunk], max_parent_words: int = 400) -> list[RetrievedChunk]:
        """Small-to-big: si >=2 hijos del mismo padre están en el top-k, se reemplazan por el padre."""
        by_parent: dict[str, list[RetrievedChunk]] = {}
        for r in results:
            if r.parent_id:
                by_parent.setdefault(r.parent_id, []).append(r)
        out: list[RetrievedChunk] = []
        emitted: set[str] = set()
        for r in results:
            siblings = by_parent.get(r.parent_id or "", [])
            parent = self.parents.get(r.parent_id or "")
            if len(siblings) >= 2 and parent and parent["words"] <= max_parent_words and len(parent["children"]) > 1:
                if r.parent_id in emitted:
                    continue
                emitted.add(r.parent_id)
                out.append(
                    RetrievedChunk(
                        id=parent["id"],
                        text=parent["text"],
                        breadcrumb=parent["breadcrumb"],
                        pages=parent["pages"],
                        parent_id=None,
                        score=max(s.score for s in siblings),
                        bm25_rank=min((s.bm25_rank for s in siblings if s.bm25_rank), default=None),
                        dense_rank=min((s.dense_rank for s in siblings if s.dense_rank), default=None),
                        bm25_score=max(s.bm25_score for s in siblings),
                        dense_score=max(s.dense_score for s in siblings),
                        expanded_from=[s.id for s in siblings],
                    )
                )
            else:
                out.append(r)
        return out


@lru_cache(maxsize=1)
def get_index() -> HybridIndex:
    return HybridIndex.load()
