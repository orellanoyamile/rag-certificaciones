"""Embeddings con un modelo open source (paraphrase-multilingual-MiniLM-L12-v2) en ONNX int8.

¿Por qué ONNX + int8 y no sentence-transformers/torch?
  * torch pesa ~700 MB y no entra en una función serverless; onnxruntime + tokenizers ~95 MB.
  * La cuantización int8 reduce el modelo de 470 MB a 118 MB con pérdida de calidad marginal
    (coseno 0.68 -> 0.66 en nuestras pruebas) y acelera la inferencia en CPU.
  * El mismo artefacto se usa en el ETL (indexación) y en runtime (consulta), garantizando que
    documentos y preguntas vivan en el mismo espacio vectorial.
"""
from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import settings


class OnnxEmbedder:
    def __init__(self, model_dir: Path | None = None, max_tokens: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir or settings.embedding_model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_dir / "model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_names = {i.name for i in self._session.get_inputs()}
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=max_tokens or settings.embedding_max_tokens)
        self._tokenizer.enable_padding()
        self.dim = self._session.get_outputs()[0].shape[-1] or 384

    def embed(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        vectors = []
        for i in range(0, len(texts), batch_size):
            enc = self._tokenizer.encode_batch(texts[i : i + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self._session.run(None, feeds)[0]
            # Mean pooling ponderado por la máscara de atención (igual que sentence-transformers).
            pooled = (hidden * mask[..., None]).sum(axis=1) / np.clip(mask.sum(axis=1, keepdims=True), 1, None)
            vectors.append(pooled)
        mat = np.vstack(vectors).astype(np.float32)
        return mat / np.linalg.norm(mat, axis=1, keepdims=True)

    def embed_query(self, text: str) -> np.ndarray:
        return _cached_query_embedding(self, text)


@lru_cache(maxsize=1024)
def _cached_query_embedding(embedder: OnnxEmbedder, text: str) -> np.ndarray:
    # Cache de embeddings de consultas: evita recomputar la misma pregunta (p. ej. reintentos).
    return embedder.embed([text])[0]


_lock = threading.Lock()
_instance: OnnxEmbedder | None = None


def get_embedder() -> OnnxEmbedder:
    """Singleton perezoso: se carga una vez por instancia (cold start) y se reutiliza."""
    global _instance
    if _instance is None:
        with _lock:
            if _instance is None:
                _instance = OnnxEmbedder()
    return _instance
