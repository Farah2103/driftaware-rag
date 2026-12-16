"""Chat endpoint."""
from fastapi import APIRouter, Depends, HTTPException

from src.storage.database import StorageError
from api.schemas import ChatRequest
from api.services import get_rag

router = APIRouter(prefix="/v1", tags=["chatbot"])


@router.post("/chat")
def chat(request: ChatRequest, rag=Depends(get_rag)):
    if not request.query.strip():
        raise HTTPException(422, detail={"code": "EMPTY_QUERY", "message": "Query is required"})
    try:
        result = rag.answer(request.query, mode=request.mode)
    except StorageError:
        raise HTTPException(503, detail={"code": "STORAGE_ERROR",
                                         "message": "Interaction storage unavailable"}) from None
    if result["status"] != "ok":
        raise HTTPException(503, detail={"code": result.get("error_code") or "RAG_ERROR",
                                         "message": "RAG service unavailable"})
    # Preserve provenance and scores while excluding raw retrieved text.
    return {**result, "retrieved_documents": [
        {k: h[k] for k in ("chunk_id", "document_id", "version", "rank", "score") if k in h}
        for h in result["retrieved_documents"]
    ]}
