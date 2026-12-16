"""Local corpus administration endpoints."""
import os
import secrets
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from api.services import get_remediation_service
from src.storage.database import StorageError
from src.simulation.runner import CampaignBusy, campaign_lock

router = APIRouter(prefix="/v1/corpus", tags=["corpus"])


class ReindexRequest(BaseModel):
    corpus_version: str = Field(pattern=r"^v[1-9][0-9]*$", max_length=20)


def require_admin(x_admin_token: str | None = Header(default=None)):
    expected = os.environ.get("CORPUS_ADMIN_TOKEN")
    if not expected or not x_admin_token or not secrets.compare_digest(
            expected.encode(), x_admin_token.encode()):
        raise HTTPException(403, detail={"code": "ADMIN_REQUIRED", "message": "Admin token required"})


@router.get("/versions")
def versions(service=Depends(get_remediation_service)):
    try:
        return service.versions()
    except (OSError, KeyError, ValueError, RuntimeError):
        raise HTTPException(503, detail={"code": "CORPUS_UNAVAILABLE",
                                         "message": "Corpus status unavailable"}) from None


@router.post("/reindex", dependencies=[Depends(require_admin)])
def reindex(request: ReindexRequest, service=Depends(get_remediation_service)):
    try:
        # Partage le verrou local avec les campagnes de simulation.
        with campaign_lock(service.manager.settings.storage_dir):
            result = service.reindex(request.corpus_version)
    except CampaignBusy:
        raise HTTPException(409, detail={"code": "CAMPAIGN_BUSY",
                                         "message": "Une simulation ou remédiation est en cours"}) from None
    except ValueError:
        raise HTTPException(409, detail={"code": "CORPUS_CONFLICT",
                                         "message": "Corpus or validation inputs do not match"}) from None
    except StorageError:
        raise HTTPException(503, detail={"code": "AUDIT_STORAGE_ERROR",
                          "message": "Check the active index before retrying"}) from None
    except (OSError, KeyError, RuntimeError):
        raise HTTPException(503, detail={"code": "REINDEX_UNAVAILABLE",
                          "message": "Check the active index before retrying"}) from None
    if result["status"] == "rejected":
        raise HTTPException(409, detail={"code": "QUALITY_GATES_BLOCKED",
                                         "message": result["reason"], "remediation": result})
    if result["status"] == "failed":
        raise HTTPException(503, detail={"code": "REMEDIATION_FAILED",
                          "message": result["reason"], "remediation": result})
    return result
