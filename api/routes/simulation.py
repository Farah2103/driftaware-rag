"""Single bounded background job; API listens on localhost by default."""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Literal
from uuid import uuid4
from datetime import datetime,timezone
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel,Field
from api.routes.monitoring import repo
from src.simulation.scenarios import load_scenarios
from pathlib import Path
from src.config import get_settings
import os,secrets

router=APIRouter(prefix="/v1/simulation",tags=["simulation"])
pool=ThreadPoolExecutor(max_workers=1)
lock=Lock()
pending={}

class SimulationRequest(BaseModel):
    scenario:str="all"
    n_queries:int=Field(30,ge=1,le=1000)
    seed:int=Field(42,ge=0)
    intensity:float|None=Field(None,ge=0,le=1)
    mode:Literal["deterministic","offline"]="deterministic"
    experimental_replay:bool=False

def execute(cid,args):
    try:
        from scripts.run_simulation import main
        code=main(args)
        if code:
            raise RuntimeError("Simulation preflight failed")
    except Exception as exc:
        repository=repo()
        record=repository.get_campaign(cid) or pending[cid]
        record.update(status="failed",error_code=type(exc).__name__,finished_at=datetime.now(timezone.utc).isoformat())
        repository.save_campaign(record)
    finally:
        with lock:
            pending.pop(cid,None)

@router.post("/run",status_code=202)
def run(body:SimulationRequest,request:Request):
    token=os.environ.get("CORPUS_ADMIN_TOKEN")
    local=request.client and request.client.host in {"127.0.0.1","::1","localhost","testclient"}
    provided=request.headers.get("x-admin-token","")
    if not local and (not token or not secrets.compare_digest(token,provided)):
        raise HTTPException(403,detail={"code":"LOCAL_ADMIN_REQUIRED","message":"Use localhost or an admin token"})
    scenarios=load_scenarios(Path("configs/scenarios.yaml"))
    names=[s["code"] for s in scenarios]
    if body.scenario!="all" and body.scenario not in names:
        raise HTTPException(422,detail={"code":"UNKNOWN_SCENARIO","message":"Unknown scenario"})
    with lock:
        if pending or (Path(get_settings().storage_dir)/".rag-simulation.lock").exists():
            raise HTTPException(409,detail={"code":"CAMPAIGN_BUSY","message":"Simulation already running"})
        cid="CAMP-"+uuid4().hex
        pending[cid]={"campaign_id":cid,"status":"pending","completed_weeks":0,"total_weeks":len(names) if body.scenario=="all" else names.index(body.scenario)+1,
                      "started_at":datetime.now(timezone.utc).isoformat()}
        args=["--campaign-id",cid,"--n-queries",str(body.n_queries),"--seed",str(body.seed),"--through",body.scenario,"--mode",body.mode,"--split","test","--bitext-fraction","0.2"]
        if body.intensity is not None: args+=["--intensity",str(body.intensity)]
        if body.experimental_replay: args+=["--experimental-replay"]
        pool.submit(execute,cid,args)
        return pending[cid].copy()

@router.get("/{campaign_id}")
def status(campaign_id:str):
    record=repo().get_campaign(campaign_id)
    if record: return record
    with lock:
        if campaign_id in pending: return pending[campaign_id].copy()
    raise HTTPException(404,detail={"code":"CAMPAIGN_NOT_FOUND","message":"Unknown campaign"})
