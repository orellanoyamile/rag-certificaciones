"""Servidor local: API + frontend estático en http://localhost:8000 (en Vercel, public/ lo sirve la CDN).

  python scripts/serve_local.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import uvicorn
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.index import app  # noqa: E402

app.mount("/", StaticFiles(directory=ROOT / "public", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
