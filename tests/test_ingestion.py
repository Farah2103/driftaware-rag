"""Tests unitaires d'ingestion: fixtures locales, pas de reseau."""

import hashlib
import json

import pytest

from src.rag.ingestion import CorpusValidationError, load_documents


@pytest.fixture
def doc():
    return dict(document_id="DOC-001", version=1, title="Plan", category="SUBSCRIPTION",
                language="en", content="The plan costs 49 MAD.",
                valid_from="2026-01-05T00:00:00Z", valid_to=None,
                status="active", source="novatel_synthetic")


def write_snapshot(path, docs=None, *, raw=None, **overrides):
    if raw is None:
        raw = "".join(json.dumps(d) + "\n" for d in docs).encode("utf-8")
    manifest = dict(schema_version=1, corpus_version="v1", effective_at="2026-01-05T00:00:00Z",
                    document_count=len(docs) if docs is not None else 1,
                    documents_sha256=hashlib.sha256(raw).hexdigest())
    manifest.update(overrides)
    (path / "documents.jsonl").write_bytes(raw)
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_load_valid_snapshot(tmp_path, doc):
    assert load_documents(write_snapshot(tmp_path, [doc])) == [doc]


def test_empty_snapshot(tmp_path):
    assert load_documents(write_snapshot(tmp_path, [])) == []


@pytest.mark.parametrize("file", ["manifest.json", "documents.jsonl"])
def test_missing_file(tmp_path, doc, file):
    write_snapshot(tmp_path, [doc])
    (tmp_path / file).unlink()
    with pytest.raises(CorpusValidationError, match="Impossible de lire"):
        load_documents(tmp_path)


def test_hash_mismatch(tmp_path, doc):
    write_snapshot(tmp_path, [doc])
    p = tmp_path / "documents.jsonl"
    p.write_bytes(p.read_bytes().replace(b"49", b"99"))
    with pytest.raises(CorpusValidationError, match="SHA-256"):
        load_documents(tmp_path)


def test_count_mismatch(tmp_path, doc):
    with pytest.raises(CorpusValidationError, match="document_count"):
        load_documents(write_snapshot(tmp_path, [doc], document_count=2))


@pytest.mark.parametrize("raw", [b"not json\n", b"[]\n", b'{"x":1,"x":2}\n', b'{"x":NaN}\n', b"\n"])
def test_bad_json(tmp_path, raw):
    with pytest.raises(CorpusValidationError, match="JSON"):
        load_documents(write_snapshot(tmp_path, raw=raw))


def test_invalid_utf8(tmp_path):
    with pytest.raises(CorpusValidationError, match="UTF-8"):
        load_documents(write_snapshot(tmp_path, raw=b"\xff"))


@pytest.mark.parametrize("key,value", [
    ("document_id", ""), ("version", 0), ("version", True), ("version", "1"),
    ("title", " "), ("content", ""), ("content", "Price: {{price}}"),
    ("status", "retired"), ("valid_from", "2026-01-06T00:00:00Z"),
    ("valid_from", "2026-01-05"), ("valid_from", "2026-01-05T00:00:00"),
    ("valid_to", "2026-01-05T00:00:00Z"), ("valid_to", "2026-01-04T00:00:00Z"),
])
def test_invalid_document(tmp_path, doc, key, value):
    doc[key] = value
    with pytest.raises(CorpusValidationError):
        load_documents(write_snapshot(tmp_path, [doc]))


def test_missing_valid_to(tmp_path, doc):
    del doc["valid_to"]
    with pytest.raises(CorpusValidationError, match="valid_to"):
        load_documents(write_snapshot(tmp_path, [doc]))


def test_duplicate_document_id(tmp_path, doc):
    with pytest.raises(CorpusValidationError, match="duplique"):
        load_documents(write_snapshot(tmp_path, [doc, dict(doc, version=2)]))


@pytest.mark.parametrize("overrides", [dict(schema_version=2), dict(schema_version=True),
    dict(corpus_version="v0"), dict(document_count=True), dict(documents_sha256="abc"),
    dict(effective_at="not a date")])
def test_invalid_manifest(tmp_path, doc, overrides):
    with pytest.raises(CorpusValidationError):
        load_documents(write_snapshot(tmp_path, [doc], **overrides))


def test_valid_to_exclusive(tmp_path, doc):
    doc["valid_to"] = "2026-01-06T00:00:00Z"
    assert load_documents(write_snapshot(tmp_path, [doc])) == [doc]
    with pytest.raises(CorpusValidationError, match="non valide"):
        load_documents(write_snapshot(tmp_path, [doc], effective_at=doc["valid_to"]))
