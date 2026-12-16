"""Comparaison supervisée sans fuite de groupes; sélection sur F1 macro validation."""
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from src.nlp.preprocessing import normalize_text


class IntentClassifier:
    def __init__(self, name, estimator, categories, embedder=None):
        self.name, self.estimator, self.categories, self.embedder = name, estimator, categories, embedder

    def predict(self, text, *, embedding=None):
        if self.name == "e5_logistic":
            if embedding is None:
                if self.embedder is None:
                    raise ValueError("E5 unavailable")
                embedding = self.embedder.encode_queries([text])[0]
            x = np.asarray(embedding).reshape(1, -1)
        else:
            x = [text]
        intent = str(self.estimator.predict(x)[0])
        confidence = float(self.estimator.predict_proba(x).max()) if hasattr(self.estimator, "predict_proba") else None
        return dict(intent=intent, category=self.categories[intent], confidence=confidence)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        joblib.dump(dict(name=self.name, estimator=self.estimator, categories=self.categories), tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path, *, embedder=None):
        return cls(**joblib.load(path), embedder=embedder)


def _metrics(estimator, x, y, labels):
    start = perf_counter()
    pred = estimator.predict(x)
    ms = (perf_counter()-start)*1000/max(1,len(y))
    p,r,f,_ = precision_recall_fscore_support(y,pred,average="macro",zero_division=0)
    return dict(accuracy=float(accuracy_score(y,pred)), precision_macro=float(p), recall_macro=float(r),
                f1_macro=float(f), labels=list(labels), confusion_matrix=confusion_matrix(y,pred,labels=labels).tolist(),
                latency_ms_per_query=ms, n_queries=len(y))


def train_intent_classifier(train, validation, *, embedder=None, seed=42, fast=False):
    if not fast and embedder is None:
        raise ValueError("E5 required for full comparison")
    if set(train.group_id)&set(validation.group_id):
        raise ValueError("Train/validation groups overlap")
    x, v = train["query"].tolist(), validation["query"].tolist()
    y, vy = train["intent"].tolist(), validation["intent"].tolist()
    labels = sorted(set(y))
    cats = train.groupby("intent")["category"].agg(lambda s:s.mode().iloc[0]).to_dict()
    def lexical(est):
        return Pipeline([("tfidf",TfidfVectorizer(preprocessor=normalize_text,ngram_range=(1,2),max_features=35000,sublinear_tf=True)),("model",est)])
    models = {"tfidf_logistic": (lexical(OneVsRestClassifier(LogisticRegression(max_iter=300,solver="liblinear",random_state=seed))),x,v),
              "tfidf_linear_svc": (lexical(LinearSVC(random_state=seed)),x,v)}
    if not fast:
        a,b = embedder.encode_queries(x),embedder.encode_queries(v)
        models["e5_logistic"] = (LogisticRegression(max_iter=500,random_state=seed),a,b)
    metrics = {}
    for name,(model,xt,xv) in models.items():
        start = perf_counter()
        model.fit(xt,y)
        elapsed = (perf_counter()-start)*1000
        metrics[name] = _metrics(model,xv,vy,labels)
        metrics[name]["training_ms"]=elapsed
    name = max(metrics,key=lambda n:metrics[n]["f1_macro"])
    return dict(classifier=IntentClassifier(name,models[name][0],cats,embedder), selected_model=name,
                validation_metrics=metrics, logistic_model=models["tfidf_logistic"][0])
