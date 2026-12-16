"""Exploration des topics de trafic via KMeans et termes TF-IDF."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from src.storage.repositories import redact


def discover_topics(queries, embeddings, *, seed=42):
    if not queries:
        return []
    x = np.asarray(embeddings)
    if x.ndim != 2 or len(x)!=len(queries):
        raise ValueError("Invalid embedding shape")
    k = min(5, len(queries), len(np.unique(x,axis=0)))
    labels = KMeans(n_clusters=k,random_state=seed,n_init=10).fit_predict(x)
    clean = [redact(q) for q in queries]
    try:
        vectorizer=TfidfVectorizer(stop_words="english").fit(clean)
        X=vectorizer.transform(clean)
        terms=vectorizer.get_feature_names_out()
    except ValueError:
        X=None
    result=[]
    for i in sorted(set(labels)):
        ids=np.flatnonzero(labels==i)
        keywords=[] if X is None else [str(terms[j]) for j in np.asarray(X[ids].mean(axis=0)).ravel().argsort()[-5:][::-1]]
        result.append(dict(topic_id=int(i),size=len(ids),keywords=keywords,example_queries=[clean[j] for j in ids[:3]]))
    return result
