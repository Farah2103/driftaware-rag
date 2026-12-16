"""Initialize local storage and the first index without overwriting existing state."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-model", action="store_true",
                        help="Explicitly allow downloading the pinned E5 model")
    args = parser.parse_args()
    from src.config import get_settings
    from src.storage.database import create_database
    from src.rag.indexer import build_index, activate_index, load_index

    settings = get_settings()
    storage = Path(settings.storage_dir)
    storage.mkdir(parents=True, exist_ok=True)
    db = create_database(settings.database_url)
    print("SQLite:", db.path)
    embedder = None
    if args.prepare_model:
        from src.rag.embeddings import EmbeddingService
        embedder = EmbeddingService(settings, local_files_only=False)
        print("E5 disponible dans le cache.")
    current = storage / "indexes" / "CURRENT.json"
    if current.exists():
        import json
        pointer = json.loads(current.read_text(encoding="utf-8"))
        _, _, manifest = load_index(pointer["index_version"], storage_dir=storage)
        if pointer.get("schema_version") != 1 or pointer.get("corpus_version") != manifest["corpus_version"]:
            raise ValueError("Invalid active index pointer")
        print("Index existant conservé:", manifest["index_version"])
        return
    if embedder is None:
        from src.rag.embeddings import EmbeddingService
        embedder = EmbeddingService(settings, local_files_only=True)
    manifest = build_index(Path(settings.data_dir) / "corpus" / "v1", storage / "indexes",
                           embedder, top_k=settings.top_k, chunk_size=settings.chunk_size,
                           overlap=settings.chunk_overlap)
    if current.exists():
        raise RuntimeError("An index already exists; publication cancelled")
    activate_index(manifest["index_version"], storage_dir=storage)
    print("Premier index activé:", manifest["index_version"])


if __name__ == "__main__":
    main()
