"""Modelo contextual: encoder multilingüe con ajuste de la última capa.

Se conserva clasificación; 
el reconocimiento de entidades y el generador no forman parte
de este proyecto.

Los pesos deben estar en la caché local de Hugging Face con la revisión fijada
en MODEL_REVISION. La descarga se hace una vez, con conexión:
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, revision=MODEL_REVISION)
"""
from __future__ import annotations

import os
import random
from pathlib import Path

from src.data.loader import LABELS

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
SEED = 42


def seed_all(seed: int = SEED) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def local_snapshot() -> str:
    """Ruta local del modelo. Falla si no está descargado; nunca descarga en silencio."""
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True, token=False)


def is_available() -> bool:
    """True si el modelo ya está en la caché local con la revisión fijada."""
    try:
        local_snapshot()
        return True
    except Exception:
        return False


def fine_tune_classifier(train, validation, epochs: int = 2, labels=LABELS, device: str = "cpu"):
    """Entrena la última capa del encoder y una cabeza nueva.

    Se conserva el estado con menor pérdida en validación. El conjunto de prueba
    no interviene en el entrenamiento ni en la selección.
    """
    import torch
    from sklearn.metrics import f1_score
    from torch import nn
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    seed_all()
    if device not in {"cpu", "cuda", "mps"}:
        raise ValueError("Dispositivo permitido: cpu, cuda o mps")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible; usa CPU")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS no está disponible; usa CPU")

    path = local_snapshot()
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
    # La cabeza de clasificación es nueva: solo se entrena la última capa y la cabeza.
    for p in model.parameters():
        p.requires_grad = False
    for part in [model.bert.encoder.layer[-1], model.bert.pooler, model.classifier]:
        for p in part.parameters():
            p.requires_grad = True
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.01)

    def encode(texts):
        batch = tok(list(texts), padding=True, truncation=True, max_length=48, return_tensors="pt")
        return {k: v.to(device) for k, v in batch.items()}

    val_x = encode(validation.text)
    val_y = torch.tensor([labels.index(y) for y in validation.label], device=device)
    history, best_loss, best_state = [], float("inf"), None
    for epoch in range(epochs):
        model.train()
        losses = []
        order = torch.randperm(len(train)).tolist()
        for start in range(0, len(order), 8):
            batch = train.iloc[order[start:start + 8]]
            x = encode(batch.text)
            y = torch.tensor([labels.index(lbl) for lbl in batch.label], device=device)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(**x).logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            logits = model(**val_x).logits
            val_loss = nn.functional.cross_entropy(logits, val_y).item()
        history.append(
            dict(
                epoch=epoch + 1,
                train_loss=sum(losses) / len(losses),
                validation_loss=val_loss,
                validation_macro_f1=f1_score(val_y.cpu(), logits.argmax(-1).cpu(), average="macro", zero_division=0),
            )
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.copy_(best_state[n])
    model.eval()
    return tok, model, history


def contextual_predict(tokenizer, model, texts, labels=LABELS) -> list[str]:
    import torch

    out = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for start in range(0, len(texts), 8):
            batch = tokenizer(list(texts)[start:start + 8], padding=True, truncation=True, max_length=48, return_tensors="pt")
            batch = {k: v.to(device) for k, v in batch.items()}
            out.extend(labels[int(i)] for i in model(**batch).logits.argmax(-1))
    return out


def save_trainable_checkpoint(model, path) -> None:
    """Guarda solo los pesos entrenados (safetensors). El encoder base se recupera de la revisión fijada."""
    from safetensors.torch import save_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {n: p.detach().cpu().contiguous() for n, p in model.named_parameters() if p.requires_grad}
    save_file(state, str(path), metadata={"encoder": MODEL_ID, "revision": MODEL_REVISION})


def load_trainable_checkpoint(model, path) -> None:
    import torch
    from safetensors.torch import load_file

    state = load_file(str(path))
    expected = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if set(state) != set(expected):
        raise ValueError("El checkpoint no corresponde a los parámetros entrenables del modelo")
    with torch.no_grad():
        for n, p in expected.items():
            if p.shape != state[n].shape:
                raise ValueError(f"Dimensión incompatible: {n}")
            p.copy_(state[n])
