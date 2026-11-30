"""Predicción de categoría con el modelo clásico exportado.

El modelo se carga desde models/ sin reentrenarlo. Las probabilidades son puntuaciones
del clasificador; no están calibradas y no deben leerse como probabilidades reales.
"""
from __future__ import annotations

from pathlib import Path

from src.data.loader import LABELS, ROOT

CLASSIC_MODEL_PATH = ROOT / "models" / "clasico.joblib"


def load_classifier(path: Path = CLASSIC_MODEL_PATH):
    import joblib

    model = joblib.load(path)
    if set(model.classes_) != set(LABELS):
        raise ValueError(f"El modelo no predice las categorías esperadas: {sorted(model.classes_)}")
    return model


def category_probabilities(model, text: str) -> dict[str, float]:
    """Puntuación por categoría para un texto. Suman 1 por construcción del modelo."""
    scores = model.predict_proba([text])[0]
    return {str(label): float(score) for label, score in zip(model.classes_, scores)}


def predict_label(probabilities: dict[str, float]) -> str:
    """Categoría con mayor puntuación. En empate gana la primera en orden alfabético."""
    return max(sorted(probabilities), key=lambda label: probabilities[label])


def load_contextual():
    """Clasificador contextual (requiere caché del encoder y el checkpoint)."""
    from src.classification.contextual_classifier import load_contextual_classifier

    return load_contextual_classifier()


def load_by_kind(kind: str):
    """Carga el clasificador indicado en la configuración: 'clasico' o 'contextual'."""
    if kind == "clasico":
        return load_classifier()
    if kind == "contextual":
        return load_contextual()
    raise ValueError(f"Clasificador desconocido: {kind!r}")
