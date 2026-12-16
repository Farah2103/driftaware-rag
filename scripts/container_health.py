"""Read-only container readiness check; never downloads models."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from urllib.request import urlopen


def main():
    try:
        from src.config import get_settings
        from src.rag.indexer import load_index
        from src.rag.ingestion import load_documents
        from src.storage.database import database_path
        from huggingface_hub import snapshot_download
        import os
        import re

        settings = get_settings()
        version = os.environ.get("OFFICIAL_CORPUS_VERSION", "v1")
        if not re.fullmatch(r"v[1-9][0-9]*", version):
            raise ValueError("Invalid official version")
        load_documents(Path(settings.data_dir) / "corpus" / version)
        pointer = json.loads((Path(settings.storage_dir) / "indexes" / "CURRENT.json").read_text())
        _, _, manifest = load_index(pointer["index_version"], storage_dir=settings.storage_dir)
        if (pointer.get("schema_version") != 1
                or pointer.get("corpus_version") != manifest["corpus_version"]
                or manifest["embedding_model"] != settings.embedding_model
                or manifest["embedding_revision"] != settings.embedding_revision
                or manifest["chunk_count"] < 1):
            raise ValueError("Incompatible index")
        snapshot = Path(snapshot_download(settings.embedding_model, revision=settings.embedding_revision,
                    cache_dir=str(Path(settings.storage_dir) / "cache" / "huggingface"),
                    local_files_only=True))
        if not (snapshot / "modules.json").is_file() or not (snapshot / "config.json").is_file():
            raise ValueError("Incomplete model cache")
        if not any((snapshot / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
            raise ValueError("Model weights missing")
        db = database_path(settings.database_url)
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
            conn.execute("SELECT request_id FROM interactions LIMIT 1")
        for url in ("http://127.0.0.1:8000/health", "http://127.0.0.1:5000/health"):
            with urlopen(url, timeout=4) as response:
                if response.status != 200:
                    raise RuntimeError("Service unavailable")
        return 0
    except Exception as exc:
        print("Not ready:", type(exc).__name__, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
