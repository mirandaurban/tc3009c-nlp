"""Regla explícita de abstención.

Se responde solo si se cumplen las dos condiciones con el documento principal:
1. El puntaje de similitud es al menos `min_score`.
2. Al menos `min_overlap` de los términos con contenido de la consulta aparecen en el documento.

Los umbrales se calibran SOLO con validación. La calibración maximiza la exactitud balanceada
(promedio de la tasa de aciertos en respuestas y en abstenciones). En empate se elige el
umbral más alto, que es el más conservador.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.generation.answer_builder import term_overlap


@dataclass(frozen=True)
class Thresholds:
    min_score: float
    min_overlap: float


def decide(query: str, top_result: dict | None, thresholds: Thresholds) -> tuple[bool, str]:
    """Devuelve (responder, motivo)."""
    if top_result is None:
        return False, "sin_resultados"
    if top_result["score"] < thresholds.min_score:
        return False, "puntaje_bajo"
    overlap = term_overlap(query, f"{top_result['title']}. {top_result['text']}")
    if overlap < thresholds.min_overlap:
        return False, "sin_coincidencia_de_terminos"
    return True, "evidencia_suficiente"


def balanced_accuracy(answers: list[bool], expected: list[bool]) -> float:
    answers, expected = np.asarray(answers, bool), np.asarray(expected, bool)
    tpr = (answers & expected).sum() / max(expected.sum(), 1)
    tnr = (~answers & ~expected).sum() / max((~expected).sum(), 1)
    return float((tpr + tnr) / 2)


def calibrate(rows: list[dict], score_grid=None, overlap_grid=None) -> tuple[Thresholds, float]:
    """Busca los umbrales con mejor exactitud balanceada sobre filas de validación.

    Cada fila: {"query": str, "top": dict | None, "expected_answer": bool}.
    """
    if score_grid is None:
        score_grid = np.round(np.arange(0.0, 0.601, 0.025), 3)
    if overlap_grid is None:
        overlap_grid = np.round(np.arange(0.0, 1.001, 0.1), 2)
    expected = [r["expected_answer"] for r in rows]
    best, best_key = None, None
    for s in score_grid:
        for o in overlap_grid:
            t = Thresholds(float(s), float(o))
            answers = [decide(r["query"], r["top"], t)[0] for r in rows]
            acc = balanced_accuracy(answers, expected)
            key = (round(acc, 10), float(s), float(o))  # mayor exactitud; luego umbrales más altos
            if best_key is None or key > best_key:
                best, best_key = t, key
    return best, best_key[0]
