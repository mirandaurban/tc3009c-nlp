"""Métricas de evaluación de recuperación y de decisiones."""
from __future__ import annotations

import json
from pathlib import Path

from src.data.loader import ROOT

QUERIES_PATH = ROOT / "data" / "eval" / "retrieval_queries.json"
ANSWERABLE_TYPES = {"respondible", "ambigua"}
VALID_SPLITS = {"validation", "test"}
VALID_TYPES = {"respondible", "parcial", "ambigua", "sin_evidencia", "fuera_de_alcance"}


def load_queries(path: Path = QUERIES_PATH) -> list[dict]:
    """Lee las consultas etiquetadas y verifica su estructura."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))["consultas"]
    ids = [q["id"] for q in data]
    if len(set(ids)) != len(ids):
        raise ValueError("IDs de consulta duplicados")
    for q in data:
        if q["split"] not in VALID_SPLITS:
            raise ValueError(f"{q['id']}: partición inválida {q['split']!r}")
        if q["type"] not in VALID_TYPES:
            raise ValueError(f"{q['id']}: tipo inválido {q['type']!r}")
    return data


def expected_answer(query: dict) -> bool:
    """Regla de referencia: deben responderse las consultas respondibles y ambiguas."""
    return query["type"] in ANSWERABLE_TYPES


def recall_at_k(ranked: list[str], relevant: list[str], k: int) -> float:
    if not relevant:
        raise ValueError("Recall@k requiere documentos relevantes")
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: list[str]) -> float:
    for position, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1.0 / position
    return 0.0
