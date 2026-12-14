"""Descarga el modelo de embeddings OSS (int8 ONNX oficial de sentence-transformers) a artifacts/embedding_model.

El binario (113 MB) no se versiona en git: lo bajan CI, el ETL y el deploy.
  python scripts/fetch_embedding_model.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
FILES = {"onnx/model_quint8_avx2.onnx": "model.onnx", "tokenizer.json": "tokenizer.json"}
DEST = Path(__file__).resolve().parent.parent / "artifacts" / "embedding_model"


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    for remote, local in FILES.items():
        target = DEST / local
        if target.exists() and target.stat().st_size > 0:
            print(f"ok   {target.name} ({target.stat().st_size / 1e6:.1f} MB, ya existe)")
            continue
        src = hf_hub_download(REPO, remote)
        target.unlink(missing_ok=True)
        shutil.copyfile(src, target)
        print(f"get  {target.name} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
