"""Normalisation légère réservée au NLP lexical (texte RAG intact)."""
import re
import unicodedata


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Expected text")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).replace("’", "'").casefold()).strip()
