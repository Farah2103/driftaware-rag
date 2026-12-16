"""Orchestrate missing experiments without overwriting previous reports or indexes."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import sklearn
from datetime import datetime,timezone
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-queries",type=int,default=30)
    p.add_argument("--policy-limit",type=int,default=30)
    p.add_argument("--full-nlp",action="store_true",help="Also train E5 classifier; slower on CPU")
    p.add_argument("--skip-tests",action="store_true")
    p.add_argument("--skip-comparison",action="store_true")
    p.add_argument("--skip-v2-calibration",action="store_true")
    p.add_argument("--skip-final-retrieval",action="store_true")
    p.add_argument("--trace",action="store_true",help="Enable detailed MLflow traces during simulation")
    args=p.parse_args()
    if not 1<=args.n_queries<=1000 or not 1<=args.policy_limit<=1000:
        p.error("Query counts must be 1–1000")
    os.chdir(ROOT)
    env=os.environ.copy()
    # The user's explicit ensemble selection; .env cannot silently override it.
    env.update(RETRIEVAL_THRESHOLD="0.87",LLM_MODE="deterministic",ALLOW_CLOUD_FALLBACK="false",
               TRACE_ENABLED="true" if args.trace else "false",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               PYTHONUNBUFFERED="1",PYTHONUTF8="1",MLFLOW_HTTP_REQUEST_MAX_RETRIES="0")
    # Local MLflow database, no server startup required. UI can display same DB later.
    env["MLFLOW_TRACKING_URI"]="sqlite:///storage/mlflow.db"
    env.pop("REMEDIATION_CALIBRATION_RUN",None)
    for k in ("RETRIEVAL_THRESHOLD","MLFLOW_TRACKING_URI"): os.environ[k]=env[k]
    from src.config import get_settings
    settings=get_settings()
    storage=Path(settings.storage_dir)
    if storage.resolve()!=(ROOT/"storage").resolve():
        raise SystemExit("Expected local storage directory. Check STORAGE_DIR in .env.")
    packages=("numpy","pandas","scipy","sklearn","joblib","yaml","pydantic","dotenv","faiss","sentence_transformers","torch","mlflow","fastapi","uvicorn")
    missing=[x for x in packages if importlib.util.find_spec(x) is None]
    if missing:
        raise SystemExit("Missing packages: "+", ".join(missing)+"\nUse the existing venv and python -m pip install -r requirements.txt if necessary.")
    data=Path(settings.data_dir)
    for f in (data/"processed/train.csv",data/"processed/validation.csv",data/"processed/test.csv",
              data/"evaluation/test.jsonl",data/"evaluation/validation.jsonl"):
        if not f.is_file(): raise SystemExit(f"Missing file: {f}")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")+"-"+uuid4().hex[:6]
    campaign_id="CAMP-final-"+stamp
    # Every execution has its own logs; existing reports remain unchanged.
    logs=storage/"reports"/("finalization-"+stamp)
    logs.mkdir(parents=True)
    results={}
    def run(name,module,*params,optional=False):
        print("\n====",name,"====",flush=True)
        log=logs/(name+".log")
        with log.open("w",encoding="utf-8") as f:
            process=subprocess.Popen([sys.executable,"-m",module,*params],cwd=ROOT,env=env,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
            for line in process.stdout:
                print(line,end="",flush=True)
                f.write(line);f.flush()
            rc=process.wait()
        results[name]={"exit_code":rc,"log":log.name}
        (logs/"summary.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
        if rc and not optional:
            raise SystemExit(f"Stopped at {name}; see {log}")
        if rc: print("WARNING:",name,"failed; see",log,flush=True)
    run("initialize","scripts.initialize")
    pointer=storage/"indexes/CURRENT.json"
    initial_pointer=pointer.read_bytes()
    nlp=storage/"models/nlp"
    try:
        m=json.loads((nlp/"manifest.json").read_text(encoding="utf-8"))
        valid=all((nlp/f).is_file() for f in ("pipeline.joblib","ood.joblib","lexical.joblib")) and all(
            m["inputs"][s]==hashlib.sha256((data/f"processed/{s}.csv").read_bytes()).hexdigest() for s in ("train","validation"))
        valid=valid and m.get("sklearn")==sklearn.__version__ and (not args.full_nlp or not m.get("fast",True))
    except (OSError,KeyError,ValueError):
        valid=False
    if not valid:
        run("train-nlp","scripts.train_nlp",*([] if args.full_nlp else ["--fast"]))
    else:
        print("Existing compatible NLP artifacts preserved.",flush=True)
    try:
        test_valid=json.loads((nlp/"test_metrics.json").read_text(encoding="utf-8")).get("test_sha256")==hashlib.sha256((data/"processed/test.csv").read_bytes()).hexdigest()
    except (OSError,ValueError):
        test_valid=False
    if not valid or not test_valid:
        run("test-nlp","scripts.train_nlp","--evaluate-test")
    else:
        print("Existing final NLP evaluation preserved.",flush=True)
    run("preflight","scripts.run_simulation","--check","--split","test","--bitext-fraction","0.2")
    run("traffic-check","scripts.check_simulated_traffic","--n-queries",str(args.n_queries))
    run("simulation","scripts.run_simulation","--campaign-id",campaign_id,"--split","test",
        "--bitext-fraction","0.2","--n-queries",str(args.n_queries),"--experimental-replay")
    if not args.skip_comparison:
        run("policies","scripts.compare_remediation_policies","--campaign-id",campaign_id,"--limit",str(args.policy_limit))
    if not args.skip_final_retrieval:
        run("retrieval-test","scripts.evaluate_final","--run-name","final-test-"+stamp)
    if not args.skip_v2_calibration:
        report=storage/"reports/retrieval-calibration-v2/report.json"
        if not report.is_file():
            candidates=sorted((storage/"indexes").glob("idx-v2-*/manifest.json"))
            if not candidates:
                run("build-v2","scripts.build_index","--corpus-version","v2","--local-files-only")
                candidates=sorted((storage/"indexes").glob("idx-v2-*/manifest.json"))
            name="retrieval-calibration-v2" if not report.parent.exists() else "retrieval-calibration-v2-"+stamp
            run("compare-retrieval-v2","scripts.calibrate_retrieval","--index-version",candidates[0].parent.name,
                "--official-versions","v1","v2","v3","--run-name",name,"--local-files-only")
        else: print("Existing v2 calibration report preserved.",flush=True)
    run("log-existing-reports","scripts.log_existing_experiments",optional=True)
    if not args.skip_tests:
        run("tests","pytest","-q",optional=True)
    summary={"campaign_id":campaign_id,"threshold":0.87,"threshold_status":"manual_experimental",
             "production_index_unchanged":pointer.read_bytes()==initial_pointer,"results":results}
    (logs/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("\nDONE. Campaign:",campaign_id,"\nReports:",logs,flush=True)
    print("Launch UI: python -m uvicorn api.main:app --host 127.0.0.1 --port 8000")
    print("Launch MLflow: python -m mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///storage/mlflow.db")
    if any(v["exit_code"] for v in results.values()):
        print("Some optional tests failed; inspect logs.")


if __name__=="__main__":
    main()
