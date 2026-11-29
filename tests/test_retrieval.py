import pytest

from src.data.loader import load_knowledge_base
from src.retrieval.retriever import TfidfRetriever


@pytest.fixture(scope="module")
def retriever():
    return TfidfRetriever(load_knowledge_base())


def test_global_search_returns_requested_number_of_results(retriever):
    assert len(retriever.search("contraseña", top_k=3)) == 3
    assert len(retriever.search("contraseña", top_k=1)) == 1


def test_results_are_sorted_by_descending_score(retriever):
    results = retriever.search("factura reembolso tarjeta", top_k=10)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_results_contain_id_title_text_and_score(retriever):
    top = retriever.search("contraseña", top_k=1)[0]
    assert set(top) == {"id", "title", "text", "score"}
    assert top["title"] and top["text"]


def test_search_is_deterministic(retriever):
    assert retriever.search("wifi red", top_k=5) == retriever.search("wifi red", top_k=5)


def test_accent_insensitive_matching(retriever):
    with_accent = retriever.search("contraseña", top_k=1)[0]
    without_accent = retriever.search("contrasena", top_k=1)[0]
    assert with_accent["id"] == without_accent["id"]
    assert with_accent["score"] == pytest.approx(without_accent["score"])


def test_out_of_vocabulary_query_scores_zero(retriever):
    results = retriever.search("zxqv wplk", top_k=3)
    assert all(r["score"] == 0.0 for r in results)


def test_empty_query_is_rejected(retriever):
    with pytest.raises(ValueError, match="vacía"):
        retriever.search("   ")


@pytest.mark.parametrize("bad_k", [0, -1, 2.5, True])
def test_invalid_top_k_is_rejected(retriever, bad_k):
    with pytest.raises(ValueError, match="top_k"):
        retriever.search("contraseña", top_k=bad_k)


def test_empty_document_list_is_rejected():
    with pytest.raises(ValueError):
        TfidfRetriever([])


def test_duplicate_document_ids_are_rejected():
    docs = [
        {"id": "X", "title": "a", "text": "uno"},
        {"id": "X", "title": "b", "text": "dos"},
    ]
    with pytest.raises(ValueError, match="duplicados"):
        TfidfRetriever(docs)
