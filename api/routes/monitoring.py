"""Read persisted campaigns and reports; never invent metrics."""
import json
from fastapi import APIRouter,HTTPException,Query
from src.config import get_settings
from src.storage.database import create_database
from src.storage.repositories import Repository

router=APIRouter(prefix="/v1/monitoring",tags=["monitoring"])

def repo():
    return Repository(create_database(get_settings().database_url))

def select_campaign(repository,campaign_id):
    if campaign_id:
        if not repository.get_campaign(campaign_id):
            raise HTTPException(404,detail={"code":"CAMPAIGN_NOT_FOUND","message":"Unknown campaign"})
        return campaign_id
    with repository.db.connection() as conn:
        rows=[json.loads(row["payload"]) for row in conn.execute("SELECT payload FROM campaigns")]
    complete=[r for r in rows if r.get("status")=="completed"]
    return max(complete,key=lambda r:r.get("finished_at") or "")["campaign_id"] if complete else None

@router.get("/campaigns")
def campaigns():
    repository=repo()
    with repository.db.connection() as conn:
        rows=[json.loads(row["payload"]) for row in conn.execute("SELECT payload FROM campaigns")]
    return {"campaigns":sorted(rows,key=lambda r:r.get("started_at") or "",reverse=True)}

@router.get("/metrics")
@router.get("/drift")
def metrics(campaign_id:str|None=None,week:int|None=Query(None,ge=1,le=8)):
    repository=repo()
    cid=select_campaign(repository,campaign_id)
    reports=[] if cid is None else repository.list_reports(campaign_id=cid)
    return {"schema_version":1,"campaign_id":cid,"reports":[r for r in reports if week is None or r["week"]==week]}

@router.get("/alerts")
def alerts(campaign_id:str|None=None):
    repository=repo()
    cid=select_campaign(repository,campaign_id)
    return {"schema_version":1,"campaign_id":cid,"alerts":repository.list_alerts(campaign_id=cid) if cid else []}

@router.get("/experiments")
def experiments():
    from pathlib import Path
    root=Path(get_settings().storage_dir)/"reports"
    def newest(pattern):
        files=list(root.glob(pattern))
        return json.loads(max(files,key=lambda p:p.stat().st_mtime).read_text(encoding="utf-8")) if files else None
    return {"policy_comparison":newest("comparison-*/summary.json"),"retrieval_test":newest("final-test-*/report.json")}
