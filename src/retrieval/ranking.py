"""Ordenamiento de resultados de recuperación.

Los empates se resuelven por ID para que el resultado sea determinista.
"""
from __future__ import annotations


def rank_indices(scores, ids: list[str], top_k: int, candidates: list[int] | None = None) -> list[int]:
    """Índices de los `top_k` puntajes más altos, de mayor a menor.

    Si se indica `candidates`, solo se consideran esos índices.
    """
    pool = range(len(scores)) if candidates is None else candidates
    order = sorted(pool, key=lambda i: (-float(scores[i]), ids[i]))
    return order[:top_k]
