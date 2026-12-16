"""Alertes explicables. Les seuils null ne sont jamais traités comme zéro."""
from datetime import datetime, timezone
from uuid import uuid4


def evaluate_alerts(report, thresholds):
    config=thresholds.get("thresholds", thresholds)
    minimum=thresholds.get("min_support",1)
    result=[]
    def add(code,sev,metric,value,threshold,message,action):
        result.append(dict(alert_id="AL-"+uuid4().hex,campaign_id=report.get("campaign_id"),week=report.get("week"),
            phase=report.get("phase","normal"),code=code,severity=sev,metric=metric,value=value,threshold=threshold,
            message=message,recommended_action=action,status="open",created_at=datetime.now(timezone.utc).isoformat()))
    def check(group,key,code,sev,action,lower=False):
        data=report.get(group,{})
        value,limit=data.get(key),config.get(key)
        count=data.get("counts",{}).get(key,{})
        support=count.get("denominator",count.get("n_current",count.get("n_observations",report.get("n_queries",0))))
        if value is not None and limit is not None and (support or 0)>=minimum and (value<limit if lower else value>limit):
            add(code,sev,key,value,limit,f"{key}: seuil expérimental franchi",action)
    for key in ("intent_js_distance","lexical_distance"):
        check("drift",key,"QUERY_DRIFT","warning","Surveiller les requêtes et la distribution des intentions")
    check("drift","centroid_cosine_distance","SEMANTIC_DRIFT","warning","Analyser les nouveaux sujets")
    check("health","ood_rate","QUERY_DRIFT","warning","Analyser les requêtes hors distribution")
    corpus=report.get("corpus",{})
    if corpus.get("version_mismatch") is True or (report.get("official_corpus_version") and report.get("indexed_corpus_version") and report["official_corpus_version"]!=report["indexed_corpus_version"]):
        code="KNOWLEDGE_GAP" if (corpus.get("added_document_count") or 0)>0 else "CORPUS_STALE"
        add(code,"critical","version_mismatch",True,False,"Le corpus indexé diffère du snapshot officiel","Construire et évaluer un index candidat")
    check("corpus","stale_retrieval_rate","CORPUS_STALE","critical","Réindexer après validation")
    check("corpus","document_coverage","KNOWLEDGE_GAP","warning","Vérifier la couverture documentaire",lower=True)
    check("health","no_relevant_document_rate","RETRIEVAL_DEGRADED","warning","Diagnostiquer le retrieval")
    check("llm","provider_error_rate","LLM_OUTAGE","critical","Activer le fallback du routeur")
    check("health","error_rate","RETRIEVAL_DEGRADED","critical","Diagnostiquer les erreurs techniques")
    if any(v is None for v in config.values()):
        add("CONFIGURATION","info","thresholds",None,None,"Seuils manquants","Calibrer les seuils manquants")
    return result
