"""Import previously measured retrieval and remediation results into local MLflow."""
import json
from pathlib import Path
from src.config import get_settings
from src.tracking.experiment_tracker import ExperimentTracker


def flatten(data,prefix="",depth=0):
    result={}
    if depth>6 or not isinstance(data,dict): return result
    for k,v in data.items():
        if k in {"counts","confusion_matrix","schema_version"}: continue
        key=f"{prefix}.{k}" if prefix else k
        if type(v) in (int,float): result[key]=v
        elif isinstance(v,dict): result.update(flatten(v,key,depth+1))
    return result


def main():
    settings=get_settings()
    tracker=ExperimentTracker(settings)
    root=Path(settings.storage_dir)/"reports"
    for pattern in ("retrieval-calibration-*/report.json","corpus-drift-*/report.json","remediation-*/report.json","reranking-pipeline-*/report.json"):
        for path in sorted(root.glob(pattern)):
            report=json.loads(path.read_text(encoding="utf-8"))
            if "comparison" in report:
                k=str(report["top_k"])
                data={name:{version:m[k] for version,m in v["retrieval_by_official_version"].items()} for name,v in report["comparison"].items()}
            elif "results" in report: data=report["results"]
            elif "before" in report: data={p:(report.get(p) or {}).get("health",{}) for p in ("before","after")}
            else: data={"health":report.get("health",{}),"retrieval":report.get("retrieval",{}),"generation":report.get("generation",{})}
            run_id=tracker.log_run("existing-rag-experiments",path.parent.name,params={"status":report.get("status"),"split":report.get("split")},
                                  metrics=flatten(data),artifacts=[path])
            print(path.parent.name,run_id or "MLflow unavailable",flush=True)


if __name__=="__main__":
    main()
