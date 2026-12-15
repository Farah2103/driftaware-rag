"""Chargement strict d'un snapshot documentaire NovaTel, sans reseau."""

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path


class CorpusValidationError(ValueError):
    """Le snapshot ne respecte pas le contrat documentaire."""


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"cle JSON dupliquee: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"constante JSON interdite: {value}")


def _parse_object(text: str, location: str) -> dict:
    try:
        obj = json.loads(text, object_pairs_hook=_unique_object,
                         parse_constant=_reject_constant)
    except ValueError as exc:
        raise CorpusValidationError(f"{location}: JSON invalide ({exc})") from exc
    if not isinstance(obj, dict):
        raise CorpusValidationError(f"{location}: objet JSON attendu")
    return obj


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise CorpusValidationError(f"Impossible de lire {path}: {exc}") from exc


def _decode(raw: bytes, location: str) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CorpusValidationError(f"{location}: UTF-8 invalide") from exc


def _text(obj: dict, field: str, location: str) -> str:
    value = obj.get(field)
    if not isinstance(value, str) or not value.strip():
        raise CorpusValidationError(f"{location}: {field} doit etre un texte non vide")
    return value


def _utc(value: object, location: str) -> datetime:
    if not isinstance(value, str) or "T" not in value:
        raise CorpusValidationError(f"{location}: date ISO 8601 UTC attendue")
    try:
        date = datetime.fromisoformat(
            value[:-1] + "+00:00" if value.endswith("Z") else value
        )
        if date.utcoffset() != timedelta(0):
            raise ValueError("UTC requis")
    except ValueError as exc:
        raise CorpusValidationError(f"{location}: date ISO 8601 UTC invalide") from exc
    return date


def _validate_document(doc: dict, location: str, effective_at: datetime) -> None:
    for field in ("document_id", "title", "category", "language", "content", "source"):
        _text(doc, field, location)
    if doc["document_id"] != doc["document_id"].strip():
        raise CorpusValidationError(f"{location}: document_id avec espaces externes")
    if type(doc.get("version")) is not int or doc["version"] < 1:
        raise CorpusValidationError(f"{location}: version doit etre un entier positif")
    if doc.get("status") != "active":
        raise CorpusValidationError(f"{location}: status doit etre active dans un snapshot officiel")
    if "{{" in doc["content"] or "}}" in doc["content"]:
        raise CorpusValidationError(f"{location}: placeholder non resolu")
    start = _utc(doc.get("valid_from"), f"{location}: valid_from")
    if "valid_to" not in doc:
        raise CorpusValidationError(f"{location}: valid_to manquant")
    end = (None if doc["valid_to"] is None
           else _utc(doc["valid_to"], f"{location}: valid_to"))
    if end is not None and end <= start:
        raise CorpusValidationError(f"{location}: intervalle de validite invalide")
    if start > effective_at or (end is not None and effective_at >= end):
        raise CorpusValidationError(f"{location}: document non valide a effective_at")


def load_documents(corpus_dir: Path) -> list[dict]:
    """Charge les documents du snapshot apres controle du manifest et du contenu.

    Les octets lus sont les memes que ceux verifies par SHA-256.
    La date simulee effective_at, et non l'heure du PC, sert de reference.
    Aucun document invalide n'est ignore. Un snapshot vide coherent est permis.
    """
    corpus_dir = Path(corpus_dir)
    manifest_path = corpus_dir / "manifest.json"
    manifest = _parse_object(_decode(_read_bytes(manifest_path), str(manifest_path)),
                             str(manifest_path))
    location = str(manifest_path)
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise CorpusValidationError(f"{location}: schema_version=1 requis")
    version = _text(manifest, "corpus_version", location)
    if (not version.startswith("v") or not version[1:].isascii()
            or not version[1:].isdigit() or version[1:].startswith("0")):
        raise CorpusValidationError(f"{location}: corpus_version invalide")
    effective_at = _utc(manifest.get("effective_at"), f"{location}: effective_at")
    expected_count = manifest.get("document_count")
    if type(expected_count) is not int or expected_count < 0:
        raise CorpusValidationError(f"{location}: document_count invalide")
    expected_hash = _text(manifest, "documents_sha256", location).lower()
    if len(expected_hash) != 64 or any(c not in "0123456789abcdef" for c in expected_hash):
        raise CorpusValidationError(f"{location}: documents_sha256 invalide")

    path = corpus_dir / "documents.jsonl"
    raw = _read_bytes(path)
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise CorpusValidationError(f"{path}: SHA-256 different du manifest; verifier les modifications et fins de ligne")

    documents = []
    seen = set()
    # split('\n') conserve les separateurs Unicode autorises dans le texte JSON.
    lines = _decode(raw, str(path)).split("\n")
    if lines[-1] == "":
        lines.pop()
    for number, line in enumerate(lines, start=1):
        location = f"{path}: ligne {number}"
        doc = _parse_object(line, location)
        _validate_document(doc, location, effective_at)
        document_id = doc["document_id"]
        if document_id in seen:
            raise CorpusValidationError(f"{location}: document_id duplique: {document_id}")
        seen.add(document_id)
        documents.append(doc)
    if len(documents) != expected_count:
        raise CorpusValidationError(f"{path}: document_count attendu={expected_count}, obtenu={len(documents)}")
    return documents
