"""Offline tests for TF-IDF, threshold selection and comparison."""

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

from scripts.calibrate_retrieval import read_validation, _write_artifacts
from src.evaluation.calibration import calibrate_threshold, prepare_cases
from src.evaluation.retrieval_experiment import run_experiment
from src.evaluation.tfidf_baseline import TfidfBaseline
from src.llm.fallback import generate_fallback
from src.rag.guard import validate_context

NOW = "2026-02-09T10:00:00Z"


def doc(did, version, content):
    return {"document_id": did, "version": version, "content": content,
            "status": "active", "valid_from": "2026-01-05T00:00:00Z", "valid_to": None}


def chunk(did, version, text):
    return {"document_id": did, "version": version, "text": text,
            "chunk_id": f"{did}-{version}", "corpus_version": "v1"}


def label(qid, official_version, query, expected, answerable=True):
    return {"query_id": qid, "official_corpus_version": official_version,
            "query": query, "timestamp": NOW, "answerable": answerable,
            "expected_documents": expected, "is_ood": False,
            "reference_answer": "fixture" if answerable else None}


def ref(did, version):
    return {"document_id": did, "version": version}


def case(qid, group, score, relevant, answerable=True):
    return {"query_id": qid, "group_id": group, "official_version": "v1",
            "first_valid_score": score, "first_source_relevant": relevant,
            "answerable": answerable, "is_ood": not answerable}


class LexicalTests(unittest.TestCase):
    def test_rare_terms_and_unseen_queries(self):
        chunks = [chunk("a", 1, "fiber internet fiber"), chunk("b", 1, "mobile internet")]
        before = deepcopy(chunks)
        baseline = TfidfBaseline(chunks)
        self.assertEqual(baseline.search("FIBER")[0]["document_id"], "a")
        self.assertEqual(baseline.search("unseenword"), [])
        self.assertEqual(chunks, before)
        self.assertEqual(baseline.search("mobile", 1)[0]["rank"], 1)

    def test_tie_break_and_scores(self):
        baseline = TfidfBaseline([chunk("a", 1, "fiber"), chunk("b", 1, "fiber")])
        hits = baseline.search("fiber")
        self.assertEqual([h["document_id"] for h in hits], ["a", "b"])
        self.assertAlmostEqual(hits[0]["score"], 1)
        with self.assertRaises(ValueError):
            baseline.search("fiber", 0)


class CalibrationTests(unittest.TestCase):
    def test_select_coverage_with_wrong_source_constraint(self):
        cases = [case("q1", "g1", .90, True), case("q2", "g2", .80, True),
                 case("q3", "g3", .70, False, False)]
        result = calibrate_threshold(cases, max_wrong_source_rate=0,
                                     min_answer_groups=2, thresholds=[.70, .75, .80, .85, .90])
        self.assertEqual(result["recommended_threshold"], .80)
        self.assertEqual(result["selected"]["correct_source_coverage"], 1)
        self.assertEqual(result["selected"]["correct_abstention_rate"], 1)
        self.assertEqual(result["selected"]["n_wrong_source_answers"], 0)

    def test_all_abstention_and_low_support_not_selectable(self):
        cases = [case("q1", "same-group", .90, True), case("q2", "same-group", .90, True)]
        out = calibrate_threshold(cases, min_answer_groups=2, thresholds=[.8, 1])
        self.assertIsNone(out["recommended_threshold"])
        self.assertEqual(out["eligible_threshold_count"], 0)
        self.assertIsNone(out["abstain_all_baseline"]["wrong_source_rate"])

    def test_wrong_source_rate_is_among_emitted(self):
        cases = [case("q1", "g1", .90, True), case("q2", "g2", .85, False),
                 case("q3", "g3", None, False, False)]
        out = calibrate_threshold(cases, min_answer_groups=1, max_wrong_source_rate=.1,
                                  thresholds=[.80, .90])
        row = out["thresholds"][0]
        self.assertEqual(row["wrong_source_rate"], .5)
        self.assertEqual(row["n_emitted"], 2)
        self.assertEqual(out["recommended_threshold"], .90)
        self.assertEqual(out["selected"]["false_abstention_rate"], .5)

    def test_guard_replay_matches_actual_fallback_and_stale_is_not_relevant(self):
        a, b = chunk("fiber", 1, "old price"), chunk("other", 1, "other details")
        hits = [{**a, "rank": 1, "score": .95}, {**b, "rank": 2, "score": .80}]
        snapshots = {"v3": [doc("fiber", 2, "new price"), doc("other", 1, "other details")]}
        annotations = [label("q", "v3", "price?", [ref("fiber", 2)])]
        prepared = prepare_cases(annotations, {"q": hits}, snapshots, {"q": "group"})
        self.assertEqual(prepared[0]["first_valid_score"], .80)
        self.assertFalse(prepared[0]["first_source_relevant"])
        out = calibrate_threshold(prepared, min_answer_groups=1, thresholds=[.80, .81])
        for row in out["thresholds"]:
            accepted = validate_context(hits, snapshots["v3"], row["threshold"], NOW)["accepted_hits"]
            generated = generate_fallback(accepted)
            self.assertEqual(row["n_emitted"], int(bool(generated["citations"])))
        self.assertIsNone(out["recommended_threshold"])


class ExperimentTests(unittest.TestCase):
    def test_identical_chunks_queries_and_versioned_metrics(self):
        a, b = chunk("fiber", 1, "fiber price"), chunk("other", 1, "other product")
        chunks = [a, b]
        snapshots = {"v1": [doc("fiber", 1, a["text"]), doc("other", 1, b["text"])],
                     "v3": [doc("fiber", 2, "fiber new price"), doc("other", 1, b["text"])]}
        labels = [label("Q", "v1", "fiber price", [ref("fiber", 1)]),
                  label("Q", "v3", "fiber price", [ref("fiber", 2)])]
        e5 = Mock(return_value=[{**a, "rank": 1, "score": .90},
                                {**b, "rank": 2, "score": .75}])
        lexical = TfidfBaseline(chunks)
        report, observed, cases = run_experiment(labels, chunks, {"tfidf": lexical.search, "e5": e5},
                                                  snapshots, {"Q": "group"}, top_k=2,
                                                  min_answer_groups=1, max_wrong_source_rate=0)
        self.assertEqual(e5.call_count, 2)  # warm-up + one unique query, not 2 snapshots
        for call in e5.call_args_list:
            self.assertEqual(call.args, ("fiber price", 2))
        self.assertEqual(len(observed), 2)
        self.assertEqual(len(cases), 2)
        for method in ("tfidf", "e5"):
            metrics = report["comparison"][method]["retrieval_by_official_version"]
            self.assertEqual(metrics["v1"]["2"]["recall_at_2"], 1)
            self.assertEqual(metrics["v3"]["2"]["recall_at_2"], 0)
        self.assertEqual(report["calibration"]["recommended_threshold"], .90)
        json.dumps(report, allow_nan=False)

    def test_reports_no_overwrite(self):
        report = {"calibration": {"thresholds": [{"threshold": .85, "eligible": False}]}}
        with tempfile.TemporaryDirectory() as name:
            output = Path(name) / "run"
            _write_artifacts(output, report, [], [])
            saved = (output / "report.json").read_bytes()
            with self.assertRaises(FileExistsError):
                _write_artifacts(output, report, [], [])
            self.assertEqual((output / "report.json").read_bytes(), saved)
            self.assertTrue((output / "thresholds.csv").is_file())

    def test_only_validation_file_and_group_hashes(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            folder = root / "evaluation"
            folder.mkdir()
            raw = (json.dumps(label("Q", "v1", "fiber", [ref("fiber", 1)])) + "\n").encode()
            groups = json.dumps({"Q": {"split": "validation", "group_id": "g"}}).encode()
            (folder / "validation.jsonl").write_bytes(raw)
            (folder / "query_groups.json").write_bytes(groups)
            (folder / "manifest.json").write_text(json.dumps({
                "validation_sha256": hashlib.sha256(raw).hexdigest(),
                "query_groups_sha256": hashlib.sha256(groups).hexdigest()}), encoding="utf-8")
            (folder / "test.jsonl").write_bytes(b"not valid JSON - never opened")
            labels, mapping, *_ = read_validation(root, ["v1"])
            self.assertEqual(labels[0]["query_id"], "Q")
            self.assertEqual(mapping, {"Q": "g"})
            (folder / "validation.jsonl").write_bytes(raw + b"\n")
            with self.assertRaisesRegex(ValueError, "Validation hash"):
                read_validation(root, ["v1"])
