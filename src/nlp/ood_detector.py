"""Détecteur OOD expérimental par incertitude du classificateur logistique."""
import numpy as np


class OODDetector:
    def __init__(self, logistic_model, threshold):
        self.model = logistic_model
        self.threshold = float(threshold)

    def scores(self, texts):
        return 1-self.model.predict_proba(list(texts)).max(axis=1)

    @classmethod
    def calibrate(cls, model, known, unknown):
        detector = cls(model, 1.)
        a,b = detector.scores(known),detector.scores(unknown)
        candidates = np.unique(np.r_[0.,a,b,1.])
        # Maximize balanced accuracy on validation only.
        scores = [(float(((a<t).mean()+(b>=t).mean())/2),float(t)) for t in candidates]
        detector.threshold = max(scores)[1]
        return detector

    def predict(self, text, *, embedding=None, intent_prediction=None):
        score = float(self.scores([text])[0])
        return dict(is_ood=bool(score>=self.threshold), score=score, threshold=self.threshold,
                    reason="low_intent_probability" if score>=self.threshold else "in_domain_confidence")
