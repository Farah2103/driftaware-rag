"""Distance cosinus des centroïdes E5; PCA ajustée sur référence uniquement."""
import numpy as np
from sklearn.decomposition import PCA


def compute_semantic_drift(reference_embeddings, current_embeddings, *, seed=42):
    a,b=np.asarray(reference_embeddings,dtype=float),np.asarray(current_embeddings,dtype=float)
    result={"centroid_cosine_distance":None,"pca_reference":[],"pca_current":[],
            "counts":{"centroid_cosine_distance":{"n_reference":len(a),"n_current":len(b)}}}
    if not len(a) or not len(b):
        return result
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid embedding arrays")
    x,y=a.mean(0),b.mean(0)
    norm=np.linalg.norm(x)*np.linalg.norm(y)
    result["centroid_cosine_distance"]=float(np.clip(1-x@y/norm,0,2)) if norm else None
    if len(a)>=2 and a.shape[1]>=2 and np.any(a!=a[0]):
        pca=PCA(n_components=2,random_state=seed).fit(a)
        result["pca_reference"]=pca.transform(a).tolist()
        result["pca_current"]=pca.transform(b).tolist()
    return result
