"""Real scientific functions, no model download."""
import unittest
import numpy as np
from src.nlp.lexical_analysis import fit_lexical
from src.monitoring.query_drift import compute_query_drift
from src.monitoring.semantic_drift import compute_semantic_drift
from src.monitoring.alert_engine import evaluate_alerts


class DriftTests(unittest.TestCase):
    def test_query_drift_and_missing_predictions(self):
        a=[{"query":"pay invoice","predicted_intent":"invoice"}]*6
        b=[{"query":"network problem satellite","predicted_intent":"network"}]*6
        v=fit_lexical(["pay invoice","network problem"])
        d=compute_query_drift(a,b,lexical_vectorizer=v)
        self.assertAlmostEqual(d["intent_js_distance"],1.)
        self.assertAlmostEqual(d["lexical_distance"],1.)
        self.assertEqual(d["new_terms"],["satellite"])
        self.assertIsNone(compute_query_drift([],b,lexical_vectorizer=v)["intent_js_distance"])
    def test_semantic(self):
        a=np.array([[1,0],[1,0]])
        b=np.array([[0,1],[0,1]])
        self.assertAlmostEqual(compute_semantic_drift(a,b)["centroid_cosine_distance"],1.)
        self.assertAlmostEqual(compute_semantic_drift(a,a)["centroid_cosine_distance"],0.)
    def test_version_alert_even_without_citations(self):
        r=dict(campaign_id="CAMP",week=4,phase="before",official_corpus_version="v2",
               indexed_corpus_version="v1",n_queries=10,corpus={"version_mismatch":True,"added_document_count":2})
        a=evaluate_alerts(r,{"thresholds":{},"min_support":5})
        self.assertEqual(a[0]["code"],"KNOWLEDGE_GAP")
        self.assertEqual(a[0]["campaign_id"],"CAMP")
