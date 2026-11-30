"""Integración: entrada -> validación -> clasificación -> recuperación -> evidencia -> respuesta o abstención.

`SupportSystem` carga los componentes una vez. `support_system(text)` es la interfaz
de uso: usa la configuración elegida en validación (results/sistema/configuracion.json).
"""
from __future__ import annotations

import json
import re

from src.classification.predictor import category_probabilities, load_by_kind, predict_label
from src.data.loader import ROOT, load_knowledge_base
from src.generation.abstention import Thresholds, decide
from src.generation.answer_builder import extract_answer
from src.retrieval.retriever import TfidfRetriever

MAX_CHARS = 500
STRATEGIES = ("global", "condicionada", "blanda")
CONFIG_PATH = ROOT / "results" / "sistema" / "configuracion.json"
ABSTAIN_MESSAGE = (
    "No se encontró información suficiente en la base de conocimiento para responder esta "
    "solicitud. Conviene escalarla al equipo de soporte."
)


def validate_input(text) -> str | None:
    """Devuelve el motivo del rechazo, o None si la entrada es válida."""
    if not isinstance(text, str):
        return "entrada_no_textual"
    stripped = text.strip()
    if not stripped:
        return "entrada_vacia"
    if len(stripped) > MAX_CHARS:
        return "entrada_demasiado_larga"
    if not re.search(r"[^\W\d_]", stripped):
        return "sin_texto_valido"
    return None


class SupportSystem:
    def __init__(self, kb, classifier, thresholds: Thresholds, strategy: str = "blanda", beta: float = 0.0):
        if strategy not in STRATEGIES:
            raise ValueError(f"Estrategia inválida: {strategy!r}")
        self.kb = kb
        self.classifier = classifier
        self.thresholds = thresholds
        self.strategy = strategy
        self.beta = beta
        self.retriever = TfidfRetriever(kb)
        self._by_id = {d["id"]: d for d in kb}

    def retrieve(self, text: str, strategy: str | None = None, beta: float | None = None, top_k: int = 3) -> dict:
        """Clasifica y recupera sin decidir si se responde. La entrada debe ser válida."""
        strategy = strategy or self.strategy
        beta = self.beta if beta is None else beta
        probs = category_probabilities(self.classifier, text)
        label = predict_label(probs)
        if strategy == "global":
            results = self.retriever.search(text, top_k)
        elif strategy == "condicionada":
            candidates = [d["id"] for d in self.kb if d["category"] == label or d["transversal"]]
            results = self.retriever.search(text, top_k, candidate_ids=candidates)
        elif strategy == "blanda":
            bonus = {d["id"]: beta * probs[d["category"]] for d in self.kb if d["category"]}
            results = self.retriever.search(text, top_k, bonus=bonus)
        else:
            raise ValueError(f"Estrategia inválida: {strategy!r}")
        return {"label": label, "probabilities": probs, "results": results}

    def answer(self, text, strategy: str | None = None, beta: float | None = None,
               top_k: int = 3, thresholds: Thresholds | None = None) -> dict:
        reason = validate_input(text)
        if reason is not None:
            return {"input": text, "label": None, "confidence": None, "status": "invalid",
                    "answer": f"La solicitud no es válida ({reason}).", "sources": [], "reason": reason}

        retrieved = self.retrieve(text, strategy, beta, top_k)
        top = retrieved["results"][0] if retrieved["results"] else None
        ok, why = decide(text, top, thresholds or self.thresholds)
        confidence = round(max(retrieved["probabilities"].values()), 4)
        retrieved_list = [{"id": r["id"], "score": round(r["score"], 4)} for r in retrieved["results"]]

        if not ok:
            return {"input": text, "label": retrieved["label"], "confidence": confidence,
                    "status": "abstained", "answer": ABSTAIN_MESSAGE, "sources": [],
                    "reason": why, "retrieved": retrieved_list}

        doc = self._by_id[top["id"]]
        return {
            "input": text,
            "label": retrieved["label"],
            "confidence": confidence,
            "status": "answered",
            "answer": extract_answer(text, top["text"]),
            "sources": [{"id": top["id"], "title": top["title"], "score": round(top["score"], 4),
                         "source": f"documentos.json, id {top['id']} (origen: {doc['origin']})"}],
            "reason": why,
            "retrieved": retrieved_list,
        }


def build_default_system() -> SupportSystem:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Falta {CONFIG_PATH}. Ejecuta notebooks/04_sistema.ipynb para calibrar la configuración."
        )
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    thresholds = Thresholds(config["umbrales"]["min_score"], config["umbrales"]["min_overlap"])
    return SupportSystem(load_knowledge_base(), load_by_kind(config.get("clasificador", "clasico")), thresholds,
                         strategy=config["estrategia"], beta=config["beta"])


_DEFAULT: SupportSystem | None = None


def support_system(text, top_k: int = 3) -> dict:
    """Interfaz pública. Las entradas inválidas se rechazan sin cargar nada."""
    reason = validate_input(text)
    if reason is not None:
        return {"input": text, "label": None, "confidence": None, "status": "invalid",
                "answer": f"La solicitud no es válida ({reason}).", "sources": [], "reason": reason}
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = build_default_system()
    return _DEFAULT.answer(text, top_k=top_k)
