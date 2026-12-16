"""Compare never, periodic et on_alert sur le même trafic et des index privés."""
import argparse
import json
from pathlib import Path
from uuid import uuid4
from contextlib import contextmanager
from src.config import get_settings
from src.rag.embeddings import EmbeddingService
from src.rag.index_manager import IndexManager
from src.monitoring.remediation_comparison import compare_policies,make_replay,IsolatedRuntime
from src.monitoring.alert_engine import evaluate_alerts
from src.monitoring.query_drift import compute_query_drift
from src.monitoring.semantic_drift import compute_semantic_drift
from src.nlp.lexical_analysis import fit_lexical
from src.nlp.service import NLPService,NLPAugmentedRAG
from src.simulation.embedding_cache import CachedEmbedder
from src.simulation.experimental_replay import replay_reindex
from src.simulation.runner import load_thresholds,_training_texts,campaign_lock
from src.tracking.experiment_tracker import ExperimentTracker


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign-id",required=True)
    p.add_argument("--period",type=int,default=2)
    p.add_argument("--limit",type=int,default=30,help="Rejouer les N premières requêtes de chaque semaine")
    args=p.parse_args()
    settings=get_settings()
    storage=Path(settings.storage_dir)
    report=storage/"reports"/args.campaign_id
    campaign=json.loads((report/"campaign.json").read_text(encoding="utf-8"))
    if campaign["status"]!="completed" or not 1<=args.limit<=1000:
        raise ValueError("Completed campaign and valid limit required")
    weeks=[]
    traffic=Path(settings.data_dir)/"traffic"/args.campaign_id
    for path in sorted(traffic.glob("S*.jsonl")):
        rows=[json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()][:args.limit]
        weeks.append(dict(week=rows[0]["week"],official_version=rows[0]["official_corpus_version"],scenario=rows[0]["scenario"],traffic=rows))
    annotations=list({(r["query_id"],r["official_corpus_version"]):r for w in weeks for r in w["traffic"]}.values())
    embedder=CachedEmbedder(EmbeddingService(settings,local_files_only=True))
    source=IndexManager(embedder,settings=settings,official_version="v1")
    # The source production pointer is kept intact. In provided archive it is v1.
    if source.get_active_index()["corpus_version"]!="v1":
        raise ValueError("Initial v1 pointer required for comparison")
    lexical=fit_lexical(_training_texts(settings.data_dir))
    nlp=NLPService(settings,embedder)
    refs={}
    seed=campaign["seed"]
    def enrich(report,interactions,week,phase):
        current=embedder.encode_queries([r["query"] for r in interactions])
        ref,rv=refs.setdefault(report["campaign_id"],(interactions,current))
        q=compute_query_drift(ref,interactions,lexical_vectorizer=lexical)
        sem=compute_semantic_drift(rv,current,seed=seed)
        return {**q,**sem,"counts":{**q["counts"],**sem["counts"]}}
    thresholds=load_thresholds(Path("configs/monitoring.yaml"))
    replay=make_replay(annotations=annotations,enrich_report=enrich,evaluate_alerts=evaluate_alerts,thresholds=thresholds)
    class ExperimentalRuntime(IsolatedRuntime):
        @contextmanager
        def open(self):
            with super().open() as runtime:
                runtime.rag=NLPAugmentedRAG(runtime.rag,nlp)
                class Service:
                    def reindex(self,version,*,campaign_id,week):
                        return replay_reindex(runtime.manager,runtime.repository,campaign_id=campaign_id,week=week,root=self_root)
                    def run_for_alerts(self,alerts,*,campaign_id,week):
                        return self.reindex(runtime.manager.official_version,campaign_id=campaign_id,week=week)
                self_root=self.directory.parent
                runtime.service=Service()
                yield runtime
    comparison_id="comparison-"+uuid4().hex[:12]
    with campaign_lock(storage):
        out=compare_policies(weeks,source_manager=source,replay_week=replay,output_dir=storage/"reports",
            seed=seed,period=args.period,campaign_id=comparison_id,tracker=ExperimentTracker(settings),
            runtime_factory=lambda m,d,p:ExperimentalRuntime(m,d,p))
    # Existing compare_policies reports the actual measured reindex counts and durations.
    summary=storage/"reports"/comparison_id/"summary.json"
    comparison={"source_campaign":args.campaign_id,"n_queries_per_week_max":args.limit,"mode":"deterministic",
                "activation_scope":"isolated_experiment","production_approved":False,"policies":{}}
    for name,policy in out["policies"].items():
        metrics={}
        for key in ("recall_at_5","citation_precision","abstention_rate","stale_retrieval_rate","error_rate","latency_p95_ms"):
            vals=[r["metrics_after"].get(key) for r in policy["weeks"]]
            vals=[v for v in vals if v is not None]
            metrics["mean_weekly_"+key]=sum(vals)/len(vals) if vals else None
        comparison["policies"][name]={**policy["summary"],**metrics}
    summary.write_text(json.dumps(comparison,indent=2,allow_nan=False),encoding="utf-8")
    print("Comparaison:",summary)


if __name__=="__main__":
    main()
