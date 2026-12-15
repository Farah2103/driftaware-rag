"""Build a NovaTel candidate; optionally bootstrap the first v1 index."""
import argparse
import json

from src.config import get_settings
from src.rag.embeddings import EmbeddingService
from src.rag.indexer import activate_index, build_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus-version', choices=['v1', 'v2', 'v3'], default='v1')
    parser.add_argument('--activate', action='store_true', help='First v1 bootstrap only')
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    settings = get_settings()
    root = settings.storage_dir / 'indexes'
    if args.activate and (args.corpus_version != 'v1' or (root / 'CURRENT.json').exists()):
        parser.error('--activate is reserved for the first v1 bootstrap; build candidates without activation')
    embedder = EmbeddingService(settings, local_files_only=args.local_files_only)
    manifest = build_index(settings.data_dir / 'corpus' / args.corpus_version,
                           root, embedder, top_k=settings.top_k,
                           chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if args.activate:
        # CLI bootstrap assumes no concurrent writers. Later activation goes
        # through the remediation service and its shared lock/quality gates.
        if (root / 'CURRENT.json').exists():
            raise RuntimeError('An active index already exists')
        activate_index(manifest['index_version'], storage_dir=settings.storage_dir)
        print('Activated:', manifest['index_version'])
    else:
        print('Candidate built; active index unchanged.')


if __name__ == '__main__':
    main()
