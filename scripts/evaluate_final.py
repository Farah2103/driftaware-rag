"""Évalue sur test figé, séparément pour chaque snapshot officiel et index v1/v2/v3."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime,timezone
from uuid import uuid4
from scripts.evaluate_validation import run_validation
from src.config import get_settings
from src.rag.embeddings import EmbeddingService
from src.rag.index_manager import IndexManager
from src.rag.ingestion import load_documents
from src.rag.pipeline import RAGPipeline
from src.rag.retriever import Retriever
from src.simulation.embedding_cache import CachedEmbedder
from src.tracking.experiment_tracker import ExperimentTracker


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name",default="final-test-"+uuid4().hex[:8])
    args=p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",args.run_name):
        p.error("Invalid run name")
    settings=get_settings()
    root=Path(settings.storage_dir)/"reports"/args.run_name
    root.mkdir(parents=True,exist_ok=False)
    data=Path(settings.data_dir)/"evaluation"
    raw=(data/"test.jsonl").read_bytes()
    manifest=json.loads((data/"manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(raw).hexdigest()!=manifest["test_sha256"]:
        raise ValueError("Test hash mismatch")
    labels=[json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    embedder=CachedEmbedder(EmbeddingService(settings,local_files_only=True))
    embedder.encode_queries(list(dict.fromkeys(a["query"] for a in labels)))
    manager=IndexManager(embedder,settings=settings,official_version="v1")
    tracker=ExperimentTracker(settings)
    summary={"schema_version":1,"split":"test","test_sha256":manifest["test_sha256"],"threshold":settings.retrieval_threshold,
             "threshold_status":"experimental_manual_selection","created_at":datetime.now(timezone.utc).isoformat(),"versions":{}}
    for version in ("v1","v2","v3"):
        candidates=sorted((Path(settings.storage_dir)/"indexes").glob(f"idx-{version}-*/manifest.json"))
        if candidates:
            index=manager.inspect_candidate(candidates[0].parent.name)[0]["index_version"]
        else:
            manager.set_official_version(version)
            index=manager.build_candidate(version)["index_version"]
        official=load_documents(Path(settings.data_dir)/"corpus"/version)
        rag=RAGPipeline(Retriever(embedder,storage_dir=settings.storage_dir,index_version=index),settings=settings,official_corpus_version=version)
        report=run_validation(rag,[a for a in labels if a["official_corpus_version"]==version],official,k=settings.top_k)
        summary["versions"][version]=report
        dest=root/f"{version}.json"
        dest.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
        tracker.log_run("retrieval-final-test",f"{args.run_name}-{version}",params={"threshold":settings.retrieval_threshold,"split":"test","version":version},
            metrics=report["health"],artifacts=[dest])
        print(version, "Recall@5:", report["health"]["recall_at_5"], "MRR@5:",report["health"]["mrr_at_5"],flush=True)
    (root/"report.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
