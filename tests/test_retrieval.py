import pytest

from rag.embeddings import get_embedder
from rag.retrieval import get_index
from rag.text import tokenize


@pytest.fixture(scope="module")
def search():
    idx, emb = get_index(), get_embedder()

    def _run(q, k=5):
        res, stats = idx.hybrid_search(q, emb.embed_query(q), top_k=k)
        ids = []
        for r in res:
            ids.extend(r.expanded_from or [r.id])
        return ids, stats

    return _run


def test_tokenizer_strips_accents_and_stems():
    toks = tokenize("¿Cuál es la puntuación mínima para aprobar?")
    assert "cual" not in toks  # stopword
    assert any(t.startswith("puntuac") for t in toks)
    assert any(t.startswith("minim") for t in toks)


def test_passing_score_top1(search):
    ids, _ = search("¿Cuál es el puntaje mínimo para aprobar?")
    assert ids[0] == "mls-c01::006"


def test_domain_weights_in_top3(search):
    ids, _ = search("¿Qué porcentaje del examen corresponde a cada dominio?")
    assert "mls-c01::008" in ids[:3]


def test_exact_service_name_lexical_boost(search):
    # El modelo denso no "conoce" DeepRacer; BM25 sí y el refuerzo léxico lo lleva al top-1.
    ids, stats = search("¿Entra DeepRacer en el examen?")
    assert ids[0] == "mls-c01::026"
    assert stats["max_bm25"] > 3


def test_off_topic_has_low_relevance(search):
    _, stats = search("receta de tortilla de papas con cebolla")
    assert stats["max_dense"] < 0.27 and stats["max_bm25"] < 2


def test_embeddings_are_normalized():
    v = get_embedder().embed_query("hola")
    assert v.shape == (384,)
    assert abs(float((v**2).sum()) - 1) < 1e-3
