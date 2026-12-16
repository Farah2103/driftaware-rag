"""Entraînement NLP sur train; sélection validation; bilan test sur modèle figé."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime,timezone
import platform
import joblib
import pandas as pd
import sklearn
from src.nlp.intent_classifier import IntentClassifier,train_intent_classifier,_metrics
from src.nlp.lexical_analysis import fit_lexical
from src.nlp.ood_detector import OODDetector

# Jeux synthétiques indépendants, hors domaine NovaTel. Aucun label injecté au RAG.
OOD_VALIDATION=["How do I bake a sourdough loaf?","Explain the solar system","Who painted the Mona Lisa?",
    "What is the capital of Argentina?","How to grow tomatoes in winter?","Write a poem about mountains",
    "What are the rules of chess?","How can I train my puppy?","Solve a quadratic equation","How to repair a bicycle tire?"]
OOD_TEST=["How long should rice cook?","Name the moons of Jupiter","Explain photosynthesis",
    "How do I plant roses?","Who wrote Hamlet?","What are the rules of badminton?","Solve a geometry puzzle",
    "How do I knit a scarf?","Suggest a museum for history","How do I change the oil in a car?"]


def dump_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path)
    p.add_argument("--fast",action="store_true",help="Deux modèles TF-IDF, sans entraînement E5 du classificateur")
    p.add_argument("--evaluate-test",action="store_true",help="Évalue le modèle existant sans réentraînement")
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    from src.config import get_settings
    from src.rag.embeddings import EmbeddingService
    from src.tracking.experiment_tracker import ExperimentTracker
    settings=get_settings()
    data=args.data_dir or Path(settings.data_dir)/"processed"
    root=Path(settings.storage_dir)/"models/nlp"
    root.mkdir(parents=True,exist_ok=True)
    tracker=ExperimentTracker(settings)
    if args.evaluate_test:
        manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
        test=pd.read_csv(data/"test.csv")
        for split in ("train","validation"):
            source=data/f"{split}.csv"
            if hashlib.sha256(source.read_bytes()).hexdigest()!=manifest["inputs"][split]:
                raise ValueError(f"{split} changed since training")
            if set(test.group_id)&set(pd.read_csv(source,usecols=["group_id"]).group_id):
                raise ValueError("Test groups overlap")
        model=IntentClassifier.load(root/"pipeline.joblib")
        x=test["query"].tolist()
        if model.name=="e5_logistic":
            x=EmbeddingService(settings,local_files_only=True).encode_queries(x)
        metrics=_metrics(model.estimator,x,test.intent.tolist(),sorted(model.categories))
        detector=joblib.load(root/"ood.joblib")
        known,unknown=detector.scores(test["query"].tolist()),detector.scores(OOD_TEST)
        metrics["test_sha256"]=hashlib.sha256((data/"test.csv").read_bytes()).hexdigest()
        metrics["ood"]={"threshold":detector.threshold,"in_domain_false_positive_rate":float((known>=detector.threshold).mean()),
                        "ood_recall":float((unknown>=detector.threshold).mean()),"n_ood":len(unknown)}
        dump_json(root/"test_metrics.json",metrics)
        tracker.log_run("nlp","final-test",params={"model":model.name},metrics=metrics,artifacts=[root/"test_metrics.json"])
        print("Test NLP:",metrics["accuracy"],metrics["f1_macro"])
        return
    train,val=(pd.read_csv(data/f"{split}.csv") for split in ("train","validation"))
    embedder=None if args.fast else EmbeddingService(settings,local_files_only=True)
    result=train_intent_classifier(train,val,embedder=embedder,seed=args.seed,fast=args.fast)
    result["classifier"].save(root/"pipeline.joblib")
    detector=OODDetector.calibrate(result["logistic_model"],val["query"].tolist(),OOD_VALIDATION)
    for name,obj in (("ood",detector),("lexical",fit_lexical(train["query"].tolist()))):
        tmp=root/f"{name}.tmp"
        joblib.dump(obj,tmp)
        tmp.replace(root/f"{name}.joblib")
    manifest=dict(schema_version=1,seed=args.seed,selected_model=result["selected_model"],fast=args.fast,
       validation_metrics=result["validation_metrics"],ood_threshold=detector.threshold,
       ood_validation_provenance="10 synthetic out-of-domain validation queries; separate test examples",
       python=platform.python_version(),sklearn=sklearn.__version__,embedding_model=settings.embedding_model,
       embedding_revision=settings.embedding_revision,created_at=datetime.now(timezone.utc).isoformat(),
       inputs={s:hashlib.sha256((data/f"{s}.csv").read_bytes()).hexdigest() for s in ("train","validation")})
    dump_json(root/"manifest.json",manifest)
    (root/"test_metrics.json").unlink(missing_ok=True)
    for split,queries in (("validation",OOD_VALIDATION),("test",OOD_TEST)):
        dest=root/f"ood_{split}.jsonl"
        dest.write_text("".join(json.dumps({"query":q,"is_ood":True,"provenance":"synthetic"})+"\n" for q in queries),encoding="utf-8")
    tracker.log_run("nlp","validation-model-selection",params={"seed":args.seed,"selected_model":result["selected_model"]},
        metrics={f"{n}.{k}":v for n,m in result["validation_metrics"].items() for k,v in m.items()},artifacts=[root/"manifest.json"])
    print("NLP entraîné :",result["selected_model"])


if __name__=="__main__":
    main()
