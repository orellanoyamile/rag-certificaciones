from pathlib import Path

import pytest

from rag.chunking import chunk_document
from rag.config import settings
from rag.pdf_parser import parse_pdf

PDF = Path(settings.raw_dir) / "aws-ml-specialty-mls-c01.pdf"


@pytest.fixture(scope="module")
def chunks_and_parents():
    return chunk_document(parse_pdf(PDF), "mls-c01")


def test_parser_detects_structure():
    doc = parse_pdf(PDF)
    kinds = {e.kind for e in doc.elements}
    assert {"heading", "paragraph", "bullet", "table"} <= kinds
    assert doc.pages == 7
    # encabezados / pies de página removidos
    assert not any("PÁGINA" in e.text.upper() and "|" in e.text for e in doc.elements)


def test_chunks_respect_size_limits(chunks_and_parents):
    chunks, _ = chunks_and_parents
    assert 15 <= len(chunks) <= 60
    for c in chunks:
        assert c.words <= settings.chunk_max_words * 1.3, c.id  # margen: una lista no se corta a la mitad
        assert c.text.strip()


def test_every_chunk_has_breadcrumb_and_parent(chunks_and_parents):
    chunks, parents = chunks_and_parents
    for c in chunks:
        assert c.breadcrumb.startswith("AWS Certified Machine Learning")
        assert c.parent_id in parents
        assert c.id in parents[c.parent_id]["children"]


def test_domain_table_is_atomic(chunks_and_parents):
    chunks, _ = chunks_and_parents
    tables = [c for c in chunks if c.kind == "table" or "| Dominio |" in c.text]
    assert len(tables) == 1
    t = tables[0].text
    for pct in ("20 %", "24 %", "36 %", "100 %"):
        assert pct in t


def test_no_chunk_crosses_domains(chunks_and_parents):
    chunks, _ = chunks_and_parents
    for c in chunks:
        assert sum(f"Dominio {i}:" in c.breadcrumb for i in range(1, 5)) <= 1


def test_key_facts_survive_chunking(chunks_and_parents):
    text = "\n".join(c.text for c in chunks_and_parents[0])
    for fact in ("750", "50 preguntas", "15 preguntas sin puntaje", "AWS DeepRacer", "puntaje compensatorio"):
        assert fact in text
