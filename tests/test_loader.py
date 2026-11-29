import json

import pandas as pd
import pytest

from src.data.loader import (
    KB_PATH,
    LABELS,
    load_knowledge_base,
    load_kb_metadata,
    load_requests,
    normalize,
    validate_requests,
)


def _requests_frame():
    return pd.DataFrame(
        {
            "id": ["S1", "S2"],
            "family": ["f1", "f2"],
            "split": ["train", "test"],
            "label": ["acceso", "pagos"],
            "text": ["uno", "dos"],
            "origin": ["sintético original"] * 2,
        }
    )


# --- Corpus de solicitudes -------------------------------------------------

def test_load_requests_matches_original_partitions():
    df = load_requests()
    assert len(df) == 144
    assert df["split"].value_counts().to_dict() == {"train": 96, "validation": 24, "test": 24}
    assert df["label"].value_counts().to_dict() == {label: 36 for label in LABELS}


def _full_frame():
    """Tres particiones, una familia por partición."""
    return pd.DataFrame(
        {
            "id": ["S1", "S2", "S3"],
            "family": ["f1", "f2", "f3"],
            "split": ["train", "validation", "test"],
            "label": ["acceso", "pagos", "software"],
            "text": ["uno", "dos", "tres"],
            "origin": ["sintético original"] * 3,
        }
    )


def test_validate_requests_accepts_valid_frame():
    validate_requests(_full_frame())


def test_validate_requests_rejects_family_across_splits():
    df = _full_frame()
    df.loc[2, "family"] = "f1"  # f1 aparece en train y en test
    with pytest.raises(ValueError, match="familia aparece"):
        validate_requests(df)


def test_validate_requests_rejects_unknown_label():
    df = _requests_frame()
    df.loc[0, "label"] = "general"
    with pytest.raises(ValueError, match="Etiquetas fuera"):
        validate_requests(df)


def test_validate_requests_rejects_duplicate_ids():
    df = _requests_frame()
    df.loc[1, "id"] = "S1"
    with pytest.raises(ValueError, match="duplicados"):
        validate_requests(df)


# --- Normalización ----------------------------------------------------------

def test_normalize_keeps_accents_and_punctuation():
    assert normalize("  No   puedo entrar; ¿qué pasa?  ") == "No puedo entrar; ¿qué pasa?"


def test_normalize_rejects_non_string():
    with pytest.raises(TypeError):
        normalize(None)


# --- Base documental y metadatos -------------------------------------------

def test_kb_has_ten_documents_with_metadata():
    docs = load_knowledge_base()
    assert [d["id"] for d in docs] == [f"D{i:02d}" for i in range(1, 11)]
    by_id = {d["id"]: d for d in docs}
    assert by_id["D01"]["category"] == "acceso"
    assert by_id["D06"]["category"] == "conectividad"
    assert by_id["D09"]["transversal"] is True and by_id["D09"]["category"] is None
    assert by_id["D10"]["transversal"] is True and by_id["D10"]["category"] is None


def test_kb_json_is_not_modified_by_metadata_join():
    raw = json.loads(KB_PATH.read_text(encoding="utf-8"))
    assert all("category" not in d and "transversal" not in d for d in raw)


def test_metadata_rejects_transversal_with_category(tmp_path):
    path = tmp_path / "meta.json"
    path.write_text(json.dumps({"D01": {"category": "acceso", "transversal": True}}), encoding="utf-8")
    with pytest.raises(ValueError, match="no debe tener categoría"):
        load_kb_metadata(path)


def test_metadata_rejects_invalid_category(tmp_path):
    path = tmp_path / "meta.json"
    path.write_text(json.dumps({"D01": {"category": "general", "transversal": False}}), encoding="utf-8")
    with pytest.raises(ValueError, match="categoría inválida"):
        load_kb_metadata(path)


def test_join_rejects_document_without_metadata(tmp_path):
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"D01": {"category": "acceso", "transversal": False}}), encoding="utf-8")
    with pytest.raises(ValueError, match="sin metadatos"):
        load_knowledge_base(meta_path=meta)
