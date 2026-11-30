"""Respuesta extractiva: se devuelve una oración del documento recuperado, sin generación.

Todo lo que se muestra al usuario sale de un documento de la base y se puede verificar
por su identificador.
"""
from __future__ import annotations

import re
import unicodedata

# Palabras funcionales y de cortesía que no aportan a la coincidencia (sin acentos).
STOPWORDS = {
    "de", "la", "el", "en", "y", "a", "los", "las", "un", "una", "unos", "unas", "que", "por",
    "con", "para", "se", "su", "sus", "al", "del", "lo", "como", "mas", "pero", "o", "es", "son",
    "mi", "mis", "tu", "tus", "me", "te", "no", "si", "ya", "muy", "este", "esta", "ese", "esa",
    "hay", "cuando", "donde", "quien", "porque", "ni", "sin", "sobre", "tambien", "todo", "puedo",
    "puede", "quiero", "necesito", "hacer", "favor", "buen", "dia", "hola", "alguien", "algun",
    "saber", "tengo", "tiene", "esto", "eso", "mismo", "ser", "estar", "han", "haber",
}


def _ascii_lower(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def content_terms(text: str) -> set[str]:
    """Términos con contenido: sin acentos, de al menos 3 letras y fuera de STOPWORDS."""
    return {tok for tok in re.findall(r"[a-z0-9]+", _ascii_lower(text)) if len(tok) >= 3 and tok not in STOPWORDS}


def term_overlap(query: str, document_text: str) -> float:
    """Fracción de términos con contenido de la consulta que aparecen en el documento."""
    q = content_terms(query)
    if not q:
        return 0.0
    return len(q & content_terms(document_text)) / len(q)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;?!])\s+", text.strip())
    return [p for p in parts if p]


def extract_answer(query: str, document_text: str) -> str:
    """La oración del documento con mayor coincidencia con la consulta; en empate, la primera."""
    sentences = split_sentences(document_text)
    if not sentences:
        raise ValueError("El documento no tiene oraciones")
    return max(sentences, key=lambda s: (term_overlap(query, s), -sentences.index(s)))
