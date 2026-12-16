"""Tests NLP hors réseau. Les vecteurs factices servent uniquement aux tests."""
import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.nlp.intent_classifier import IntentClassifier, train_intent_classifier
from src.nlp.lexical_analysis import compare_lexical, fit_lexical
from src.nlp.preprocessing import normalize_text


class FakeEmbedder:
    model_name = "test-only"
    revision = "0" * 40

    def __init__(self):
        self.calls = []

    def encode_queries(self, texts):
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        for i, text in enumerate(texts):
            word = text.split()[0].lower()
            index = int.from_bytes(hashlib.sha256(word.encode()).digest()[:2], "big") % 384
            vectors[i, index] = 1
        return vectors


def frames():
    rows = []
    for intent, category, word in [
        ("billing", "PAYMENT", "invoice"),
        ("roaming", "NETWORK", "roaming"),
        ("cancel", "ACCOUNT", "cancel"),
    ]:
        for i in range(8):
            rows.append({"query": f"{word} request number {i}", "intent": intent,
                         "category": category, "group_id": f"{intent}-{i}",
                         "response": "Not a feature"})
    df = pd.DataFrame(rows)
    return (df[df["query"].str[-1].astype(int) < 6].copy(),
            df[df["query"].str[-1].astype(int) >= 6].copy())


class NLPTests(unittest.TestCase):
    def test_normalization_preserves_negation(self):
        self.assertEqual(normalize_text("  I CAN’T  pay "), "i can't pay")
        with self.assertRaises(TypeError):
            normalize_text(None)

    def test_frozen_lexical_vocabulary(self):
        vectorizer = fit_lexical(["pay invoice", "network issue"])
        vocabulary = dict(vectorizer.vocabulary_)
        result = compare_lexical(["pay invoice"], ["pay invoice satellite"], vectorizer)
        self.assertEqual(result["new_terms"], ["satellite"])
        self.assertEqual(vocabulary, vectorizer.vocabulary_)
        self.assertAlmostEqual(result["distance"], 0, places=6)
        self.assertIsNone(compare_lexical([], ["pay"], vectorizer)["distance"])

    def test_distance_changes(self):
        vectorizer = fit_lexical(["pay invoice", "network issue"])
        self.assertAlmostEqual(compare_lexical(
            ["pay invoice"], ["network issue"], vectorizer)["distance"], 1, places=6)

    def test_three_models_and_selected_predict(self):
        train, validation = frames()
        embedder = FakeEmbedder()
        result = train_intent_classifier(train, validation, embedder=embedder)
        self.assertEqual(set(result["validation_metrics"]),
                         {"tfidf_logistic", "tfidf_linear_svc", "e5_logistic"})
        self.assertEqual(embedder.calls, [train["query"].tolist(), validation["query"].tolist()])
        prediction = result["classifier"].predict("invoice request")
        self.assertEqual(set(prediction), {"intent", "category", "confidence"})
        self.assertIn(prediction["intent"], set(train["intent"]))
        for metric in result["validation_metrics"].values():
            self.assertEqual(len(metric["confusion_matrix"]), 3)
            self.assertGreaterEqual(metric["latency_ms_per_query"], 0)

    def test_save_load_without_embedding_service(self):
        train, validation = frames()
        embedder = FakeEmbedder()
        classifier = train_intent_classifier(train, validation, embedder=embedder)["classifier"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pipeline.joblib"
            classifier.save(path)
            loaded = IntentClassifier.load(path, embedder=embedder)
            self.assertEqual(classifier.predict("invoice request"), loaded.predict("invoice request"))
            self.assertIsNone(IntentClassifier.load(path).embedder)

    def test_shared_groups_rejected(self):
        train, validation = frames()
        validation.loc[validation.index[0], "group_id"] = train.iloc[0]["group_id"]
        with self.assertRaises(ValueError):
            train_intent_classifier(train, validation, embedder=FakeEmbedder())

    def test_real_embedder_required_for_training(self):
        train, validation = frames()
        with self.assertRaises(ValueError):
            train_intent_classifier(train, validation)

    def test_cli_training_and_final_evaluation(self):
        from scripts.train_nlp import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "processed"
            data.mkdir()
            train, validation = frames()
            train.to_csv(data / "train.csv", index=False)
            validation.to_csv(data / "validation.csv", index=False)
            settings = SimpleNamespace(data_dir=root, storage_dir=root / "storage",
                                       embedding_model="test-only", embedding_revision="0" * 40)
            calls = []

            class FakeTracker:
                def __init__(self, settings):
                    pass

                def log_run(self, *args, **kwargs):
                    calls.append((args, kwargs))
                    return "test-run"

            def module(name, **values):
                result = ModuleType(name)
                result.__dict__.update(values)
                return result

            modules = {
                "src.config": module("src.config", get_settings=lambda: settings),
                "src.rag.embeddings": module("src.rag.embeddings",
                    EmbeddingService=lambda settings, **kwargs: FakeEmbedder()),
                "src.tracking.experiment_tracker": module("src.tracking.experiment_tracker",
                    ExperimentTracker=FakeTracker),
            }
            args = ["train_nlp", "--data-dir", str(data)]
            with patch.dict(sys.modules, modules), patch.object(sys, "argv", args), redirect_stdout(StringIO()):
                main()
                out = settings.storage_dir / "models" / "nlp"
                manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(len(manifest["validation_metrics"]), 3)
                self.assertFalse((out / "test_metrics.json").exists())
                test = validation.copy()
                test["group_id"] = "test-" + test["group_id"]
                test.to_csv(data / "test.csv", index=False)
                with patch.object(sys, "argv", args + ["--evaluate-test"]):
                    main()
                self.assertTrue((out / "test_metrics.json").exists())
            self.assertEqual([call[0][1] for call in calls], ["validation-model-selection", "final-test"])


if __name__ == "__main__":
    unittest.main()
