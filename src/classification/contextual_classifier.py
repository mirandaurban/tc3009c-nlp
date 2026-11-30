"""Clasificador contextual listo para predecir: encoder + última capa entrenada.

`load_contextual_classifier()` necesita la caché local de Hugging Face (revisión fijada)
y el checkpoint de `models/contextual_ultima_capa.safetensors`. Si falta cualquiera, falla
con un mensaje claro; no descarga nada.
"""
from __future__ import annotations

import numpy as np

from src.classification.contextual import MODEL_REVISION, load_trainable_checkpoint, local_snapshot
from src.data.loader import LABELS, ROOT

CONTEXTUAL_CHECKPOINT = ROOT / "models" / "contextual_ultima_capa.safetensors"


class ContextualClassifier:
    """Interfaz compatible con el clásico: `classes_`, `predict_proba` y `predict`."""

    def __init__(self, tokenizer, model, labels=LABELS, batch_size: int = 8):
        self.tokenizer = tokenizer
        self.model = model
        self.classes_ = np.array(labels)
        self.batch_size = batch_size

    def predict_proba(self, texts) -> np.ndarray:
        import torch

        texts = list(texts)
        out = []
        device = next(self.model.parameters()).device
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = self.tokenizer(texts[start:start + self.batch_size], padding=True,
                                       truncation=True, max_length=48, return_tensors="pt")
                batch = {k: v.to(device) for k, v in batch.items()}
                out.append(torch.softmax(self.model(**batch).logits, dim=-1).cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, len(self.classes_)))

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]


def build_contextual_model(path: str, labels=LABELS):
    """Reconstruye el encoder con la cabeza y las capas entrenables, sin entrenar."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={name: i for i, name in enumerate(labels)},
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
    )
    for p in model.parameters():
        p.requires_grad = False
    for part in [model.bert.encoder.layer[-1], model.bert.pooler, model.classifier]:
        for p in part.parameters():
            p.requires_grad = True
    return tok, model


def load_contextual_classifier(checkpoint=CONTEXTUAL_CHECKPOINT) -> ContextualClassifier:
    if not checkpoint.exists():
        raise FileNotFoundError(f"Falta el checkpoint contextual: {checkpoint}")
    try:
        path = local_snapshot()
    except Exception as exc:  # caché ausente: mensaje claro, sin descargar
        raise RuntimeError(
            f"No hay caché local del encoder (revisión {MODEL_REVISION}). Descárgala con conexión "
            "antes de usar el clasificador contextual."
        ) from exc
    tok, model = build_contextual_model(path)
    load_trainable_checkpoint(model, checkpoint)
    return ContextualClassifier(tok, model.eval())
