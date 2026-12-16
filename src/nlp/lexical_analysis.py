"""TF-IDF figé et comparaison de centroïdes lexicaux."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from src.nlp.preprocessing import normalize_text


def fit_lexical(texts):
    return TfidfVectorizer(preprocessor=normalize_text, ngram_range=(1, 1),
                           token_pattern=r"(?u)\b\w[\w']*\b").fit(texts)


def compare_lexical(reference, current, vectorizer):
    if vectorizer is None and reference:
        vectorizer = fit_lexical(reference)
    length = lambda texts: float(np.mean([len(t.split()) for t in texts])) if texts else None
    result = dict(distance=None, new_terms=[], length_reference=length(reference),
                  length_current=length(current))
    if not reference or not current or vectorizer is None:
        return result
    a = np.asarray(vectorizer.transform(reference).mean(axis=0)).ravel()
    b = np.asarray(vectorizer.transform(current).mean(axis=0)).ravel()
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    result["distance"] = float(np.clip(1-a@b/norm, 0, 1)) if norm else (1.0 if np.linalg.norm(a)+np.linalg.norm(b)>0 else None)
    analyzer = vectorizer.build_analyzer()
    result["new_terms"] = sorted({t for q in current for t in analyzer(q)}-set(vectorizer.vocabulary_))
    return result
