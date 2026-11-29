"""Carga, normalización y validación de datos del proyecto.

Las particiones originales de `solicitudes.csv` se respetan sin modificarlas.
Los metadatos de categoría de la base documental viven en un archivo separado
(`categories.json`), de modo que `documentos.json` permanece intacto.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REQUESTS_PATH = DATA_DIR / "raw" / "solicitudes.csv"
KB_PATH = DATA_DIR / "knowledge_base" / "documentos.json"
KB_META_PATH = DATA_DIR / "knowledge_base" / "categories.json"

LABELS = ("acceso", "conectividad", "pagos", "software")
SPLITS = ("train", "validation", "test")
REQUEST_COLUMNS = {"id", "family", "split", "label", "text", "origin"}
KB_COLUMNS = {"id", "title", "text", "origin"}


def normalize(text: str) -> str:
    """Normalización conservadora: Unicode NFC y espacios colapsados.

    No se eliminan acentos, negaciones ni signos de puntuación.
    """
    if not isinstance(text, str):
        raise TypeError("Se esperaba una cadena de texto")
    return " ".join(unicodedata.normalize("NFC", text).split())


def validate_requests(df: pd.DataFrame) -> None:
    """Verifica integridad del corpus de clasificación. Lanza ValueError si falla."""
    missing = REQUEST_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en solicitudes: {sorted(missing)}")
    if df["id"].duplicated().any():
        raise ValueError("IDs de solicitud duplicados")
    if df["text"].isna().any():
        raise ValueError("Hay textos ausentes en solicitudes")
    if not set(df["label"]) <= set(LABELS):
        raise ValueError(f"Etiquetas fuera de {LABELS}: {sorted(set(df['label']) - set(LABELS))}")
    if set(df["split"]) != set(SPLITS):
        raise ValueError(f"Se requieren exactamente las particiones {SPLITS}")
    if df.groupby("family")["split"].nunique().max() > 1:
        raise ValueError("Fuga: una familia aparece en más de una partición")
    if df.groupby("text")["split"].nunique().max() > 1:
        raise ValueError("Fuga: texto idéntico en más de una partición")


def load_requests(path: Path = REQUESTS_PATH) -> pd.DataFrame:
    """Lee y valida el corpus de solicitudes con sus particiones originales."""
    df = pd.read_csv(path)
    validate_requests(df)
    return df


def load_kb_documents(path: Path = KB_PATH) -> list[dict]:
    """Lee los documentos de la base de conocimiento tal como están en el JSON."""
    docs = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(docs, list):
        raise ValueError("documentos.json debe contener una lista")
    ids = set()
    for doc in docs:
        missing = KB_COLUMNS - set(doc)
        if missing:
            raise ValueError(f"Documento {doc.get('id', '?')} sin campos: {sorted(missing)}")
        if doc["id"] in ids:
            raise ValueError(f"ID de documento duplicado: {doc['id']}")
        ids.add(doc["id"])
    return docs


def load_kb_metadata(path: Path = KB_META_PATH) -> dict[str, dict]:
    """Lee los metadatos de categoría. Cada documento debe tener exactamente una de dos formas:
    - `category` en LABELS y `transversal` False, o
    - `category` nula y `transversal` True (documento transversal sin categoría exclusiva).
    """
    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    for doc_id, info in meta.items():
        category, transversal = info.get("category"), info.get("transversal")
        if not isinstance(transversal, bool):
            raise ValueError(f"{doc_id}: 'transversal' debe ser booleano")
        if transversal and category is not None:
            raise ValueError(f"{doc_id}: un documento transversal no debe tener categoría")
        if not transversal and category not in LABELS:
            raise ValueError(f"{doc_id}: categoría inválida {category!r}")
    return meta


def load_knowledge_base(
    kb_path: Path = KB_PATH, meta_path: Path = KB_META_PATH
) -> list[dict]:
    """Une documentos y metadatos. Cada documento recibe `category` y `transversal`.

    Falla si algún documento no tiene metadatos o si hay metadatos sin documento.
    """
    docs = load_kb_documents(kb_path)
    meta = load_kb_metadata(meta_path)
    doc_ids = {d["id"] for d in docs}
    if doc_ids != set(meta):
        raise ValueError(
            f"Documentos sin metadatos: {sorted(doc_ids - set(meta))}; "
            f"metadatos sin documento: {sorted(set(meta) - doc_ids)}"
        )
    return [{**d, **meta[d["id"]]} for d in docs]
