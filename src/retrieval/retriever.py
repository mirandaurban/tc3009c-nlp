"""Recuperación interpretable: TF-IDF con similitud coseno.

Modos de búsqueda:
- Global: la consulta se compara contra todos los documentos.
- Condicionada (`candidate_ids`): solo se buscan los candidatos indicados. Un error
  de clasificación puede excluir el documento correcto.
- Con bono (`bonus`): el puntaje de similitud se suma a un bono por documento para
  ordenar, pero ningún documento queda excluido. El score devuelto es el coseno puro.

El vectorizador siempre está ajustado con todo el corpus, así que los modos son comparables.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data.loader import normalize
from src.retrieval.ranking import rank_indices


class TfidfRetriever:
    """Recuperador sobre título y contenido de cada documento.

    Parámetros del vectorizador (fijados para reproducibilidad):
    - lowercase=True y strip_accents="unicode": "contraseña" y "contrasena" coinciden.
    - ngram_range=(1, 1): solo unigramas; el corpus es pequeño.
    - Sin lista de stopwords en español: el IDF atenúa las palabras muy frecuentes.
    """

    def __init__(self, documents: list[dict]):
        if not documents:
            raise ValueError("Se requiere al menos un documento")
        self._docs = list(documents)
        self._ids = [d["id"] for d in self._docs]
        if len(set(self._ids)) != len(self._ids):
            raise ValueError("IDs de documento duplicados")
        corpus = [f"{d['title']}. {d['text']}" for d in self._docs]
        self._vectorizer = TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 1))
        self._matrix = self._vectorizer.fit_transform(corpus)

    @property
    def ids(self) -> list[str]:
        return list(self._ids)

    def search(self, query: str, top_k: int = 3, candidate_ids=None, bonus=None) -> list[dict]:
        """Devuelve los `top_k` documentos más similares, de mayor a menor.

        candidate_ids: si se indica, solo se buscan entre esos documentos.
        bonus: diccionario id -> bono que se suma al coseno solo para ordenar.
        Un score de 0.0 indica que la consulta no comparte vocabulario con el documento.
        """
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k debe ser un entero mayor o igual a 1")
        cleaned = normalize(query)
        if not cleaned:
            raise ValueError("La consulta está vacía")

        candidates = None
        if candidate_ids is not None:
            wanted = set(candidate_ids)
            unknown = wanted - set(self._ids)
            if unknown:
                raise ValueError(f"Candidatos desconocidos: {sorted(unknown)}")
            candidates = [i for i, doc_id in enumerate(self._ids) if doc_id in wanted]
            if not candidates:
                return []

        q = self._vectorizer.transform([cleaned])
        scores = cosine_similarity(q, self._matrix).ravel()
        ranking_scores = scores.copy()
        if bonus:
            for i, doc_id in enumerate(self._ids):
                ranking_scores[i] += float(bonus.get(doc_id, 0.0))
        results = []
        for i in rank_indices(ranking_scores, self._ids, top_k, candidates):
            doc = self._docs[i]
            results.append(
                {"id": doc["id"], "title": doc["title"], "text": doc["text"], "score": float(scores[i])}
            )
        return results
