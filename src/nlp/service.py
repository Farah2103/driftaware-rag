"""Décore une interaction RAG avant persistance, sans jamais lire ses labels."""
from pathlib import Path
import logging
from functools import lru_cache
from time import perf_counter
import joblib
from src.nlp.intent_classifier import IntentClassifier

log=logging.getLogger(__name__)


class NLPService:
    def __init__(self, settings, embedder=None):
        root=Path(settings.storage_dir)/"models/nlp"
        self.classifier=self.ood=None
        try:
            self.classifier=IntentClassifier.load(root/"pipeline.joblib",embedder=embedder)
            self.ood=joblib.load(root/"ood.joblib")
        except (OSError,ValueError,ImportError):
            log.warning("NLP artifacts unavailable")
    @lru_cache(maxsize=4096)
    def predict(self,query):
        if self.classifier is None:
            return {}
        pred=self.classifier.predict(query)
        out=dict(predicted_intent=pred["intent"],predicted_category=pred["category"],intent_confidence=pred["confidence"],nlp_status="partial")
        if self.ood is not None:
            ood=self.ood.predict(query,intent_prediction=pred)
            out.update(is_ood=ood["is_ood"],ood_score=ood["score"],nlp_status="ready")
            if ood["is_ood"]:
                out.update(predicted_intent="UNKNOWN",predicted_category="UNKNOWN")
        return out


class NLPAugmentedRAG:
    def __init__(self, rag, nlp):
        self.rag,self.nlp=rag,nlp
    def answer(self,query,*,context=None,mode=None):
        row=self.rag.answer(query,context=context,mode=mode)
        started=perf_counter()
        try:
            row.update(self.nlp.predict(query))
        except (ValueError,RuntimeError,TypeError):
            log.warning("NLP prediction unavailable")
        if row.get("latency_ms") is not None:
            row["latency_ms"]+=(perf_counter()-started)*1000
        return row
