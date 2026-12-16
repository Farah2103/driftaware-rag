"""Query drift: vocabulaire figé, longueurs et distribution des intentions prédites."""
from collections import Counter
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance, ks_2samp
from src.nlp.lexical_analysis import compare_lexical


def compute_query_drift(reference, current, *, lexical_vectorizer=None):
    texts=lambda rows:[r["query"] for r in rows if isinstance(r.get("query"),str) and r["query"].strip()]
    a,b=texts(reference),texts(current)
    lexical=compare_lexical(a,b,lexical_vectorizer)
    p=Counter(r["predicted_intent"] for r in reference if r.get("predicted_intent") is not None)
    q=Counter(r["predicted_intent"] for r in current if r.get("predicted_intent") is not None)
    labels=sorted(p.keys()|q.keys())
    js=float(jensenshannon([p[i] for i in labels],[q[i] for i in labels],base=2)) if p and q else None
    al,bl=[len(t.split()) for t in a],[len(t.split()) for t in b]
    ks=ks_2samp(al,bl) if al and bl else None
    return dict(intent_js_distance=js, lexical_distance=lexical["distance"],new_terms=lexical["new_terms"],
        length_reference=lexical["length_reference"],length_current=lexical["length_current"],
        query_length_wasserstein=float(wasserstein_distance(al,bl)) if al and bl else None,
        query_length_ks_statistic=float(ks.statistic) if ks is not None else None,
        query_length_ks_pvalue=float(ks.pvalue) if ks is not None else None,
        intent_distribution_reference=dict(p),intent_distribution_current=dict(q),
        counts={"intent_js_distance":{"n_reference":sum(p.values()),"n_current":sum(q.values())},
                "lexical_distance":{"n_reference":len(a),"n_current":len(b)}})
