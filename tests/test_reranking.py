"""Offline unit tests for hybrid ranking, guard preservation and policy evaluation."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.experiment_reranking import write_reports
from src.evaluation.calibration import calibrate_threshold, prepare_cases
from src.evaluation.reranking_experiment import run_reranking_experiment
from src.rag.reranker import rerank_accepted, distinct_document_margin, select_reranked_source


def chunk(doc, text, suffix="1", version=1):
    return {"document_id": doc, "version": version, "chunk_id": f"{doc}-{suffix}", "text": text}


def hit(item, score, rank):
    return {**item, "score": score, "rank": rank}


def official(item, **kwargs):
    return {"document_id": item["document_id"], "version": item["version"],
            "status": "active", "content": item["text"],
            "valid_from": "2026-01-01T00:00:00Z", "valid_to": None, **kwargs}


def annotation(qid, query, expected=None):
    return {"query_id": qid, "query": query, "official_corpus_version": "v3",
            "timestamp": "2026-02-09T10:00:00Z", "answerable": expected is not None,
            "expected_documents": [] if expected is None else [
                {"document_id": expected["document_id"], "version": expected["version"]}],
            "reference_answer": expected["text"] if expected else None, "is_ood": expected is None}


class RerankingTests(unittest.TestCase):
    def setUp(self):
        self.a = chunk("A", "fiber price 299 MAD")
        self.b = chunk("B", "mobile data 10 GB")
        self.hits = [hit(self.b, .91, 1), hit(self.a, .90, 2)]

    def test_lexical_weight_can_change_ranking_without_mutation(self):
        original = copy.deepcopy(self.hits)
        ranked = rerank_accepted(self.hits, {"A-1": .9}, alpha=.2)
        self.assertEqual(ranked[0]["chunk_id"], "A-1")
        self.assertEqual(ranked[0]["rank"], 2)
        self.assertEqual(ranked[0]["rerank_rank"], 1)
        self.assertEqual(ranked[0]["score"], .90)
        self.assertAlmostEqual(ranked[0]["rerank_score"], .8*.95 + .2*.9)
        self.assertEqual(self.hits, original)

    def test_zero_weight_preserves_e5_order(self):
        ranked = rerank_accepted(self.hits, {"A-1": 1.}, alpha=0)
        self.assertEqual([h["chunk_id"] for h in ranked], ["B-1", "A-1"])

    def test_margin_ignores_chunks_of_same_document_version(self):
        other = chunk("B", "mobile data", suffix="2")
        hits = [hit(self.b, .95, 1), hit(other, .94, 2), hit(self.a, .80, 3)]
        ranked = rerank_accepted(hits, {}, alpha=0)
        self.assertAlmostEqual(distinct_document_margin(ranked), .075)
        self.assertTrue(select_reranked_source(ranked, raw_threshold=.9, min_margin=.05))

    def test_missing_alternative_is_not_confidence(self):
        ranked = rerank_accepted(self.hits[:1], {}, alpha=0)
        self.assertIsNone(distinct_document_margin(ranked))
        self.assertEqual(select_reranked_source(ranked, raw_threshold=.9, min_margin=.01), [])
        self.assertTrue(select_reranked_source(ranked, raw_threshold=.9, min_margin=0))

    def test_null_cutoff_abstains(self):
        ranked = rerank_accepted(self.hits, {}, alpha=0)
        self.assertEqual(select_reranked_source(ranked, raw_threshold=None), [])

    def test_fused_score_never_replaces_raw_cutoff_or_substitutes_source(self):
        ranked = rerank_accepted(self.hits, {"A-1": 1.}, alpha=.2)
        self.assertGreater(ranked[0]["rerank_score"], .91)
        self.assertEqual(select_reranked_source(ranked, raw_threshold=.91), [])
        self.assertEqual(select_reranked_source(ranked, raw_threshold=.90)[0]["chunk_id"], "A-1")

    def test_ambiguous_margin_abstains(self):
        ranked = rerank_accepted(self.hits, {}, alpha=0)
        self.assertEqual(select_reranked_source(ranked, raw_threshold=.85, min_margin=.01), [])

    def test_invalid_scores_and_weights_are_rejected(self):
        for weight in (-.1, 1.1, float("nan"), True):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                rerank_accepted(self.hits, {}, alpha=weight)
        with self.assertRaises(ValueError):
            rerank_accepted(self.hits, {"A-1": 1.1}, alpha=.2)
        with self.assertRaises(ValueError):
            rerank_accepted(self.hits + self.hits, {}, alpha=.2)

    def test_empty(self):
        self.assertEqual(rerank_accepted([], {}, alpha=.2), [])
        self.assertEqual(select_reranked_source([], raw_threshold=.8), [])


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.a = chunk("A", "fiber price 299 MAD")
        self.b = chunk("B", "mobile data 10 GB")
        self.chunks = [self.a, self.b]
        self.labels = [annotation("Q1", "fiber price", self.a),
                       annotation("Q2", "mobile data", self.b), annotation("Q3", "unknown")]
        self.snapshots = {"v3": [official(self.a), official(self.b)]}
        self.groups = {"Q1": "G1", "Q2": "G2", "Q3": "G3"}
        self.raw = {"Q1": [hit(self.b, .91, 1), hit(self.a, .90, 2)],
                    "Q2": [hit(self.b, .93, 1), hit(self.a, .85, 2)],
                    "Q3": [hit(self.b, .80, 1), hit(self.a, .79, 2)]}

    def run_fixture(self):
        return run_reranking_experiment(
            self.labels, self.chunks, self.raw, self.snapshots, self.groups,
            top_k=2, max_wrong_source_rate=0, min_answer_groups=2)

    def test_hybrid_candidate_baseline_reproduced(self):
        before = copy.deepcopy(self.raw)
        report, grids, details = self.run_fixture()
        baseline = calibrate_threshold(prepare_cases(self.labels, self.raw, self.snapshots, self.groups),
                                       max_wrong_source_rate=0, min_answer_groups=2)
        self.assertEqual(grids["e5_baseline"], baseline["thresholds"])
        self.assertEqual(report["policies"][0]["status"], "no_threshold_met_constraints")
        best = report["selected_policy"]
        self.assertIsNotNone(best)
        self.assertGreater(best["alpha"], 0)
        self.assertEqual(best["selected"]["n_relevant_source_answers"], 2)
        self.assertEqual(best["selected"]["wrong_source_rate"], 0)
        self.assertEqual(best["ranking_metrics"]["1"]["hit_rate_at_1"], 1)
        self.assertEqual(report["n_policies"], 16)
        self.assertEqual(len(grids[best["policy_id"]]), 201)
        self.assertEqual(details[best["policy_id"]][0]["selected_chunk_id"], "A-1")
        self.assertFalse(report["production_pipeline_modified"])
        self.assertEqual(self.raw, before)

    def test_guard_rejects_stale_and_content_mismatch_under_every_policy(self):
        self.snapshots["v3"][0]["version"] = 2
        self.snapshots["v3"][1]["content"] = "different text"
        report, grids, details = self.run_fixture()
        self.assertEqual(report["status"], "no_policy_met_constraints")
        self.assertIsNone(report["selected_policy"])
        for rows in details.values():
            self.assertTrue(all(r["top_chunk_id"] is None for r in rows))

    def test_no_policy_with_minimum_support_unreachable(self):
        report, _, _ = run_reranking_experiment(
            self.labels, self.chunks, self.raw, self.snapshots, self.groups,
            top_k=2, max_wrong_source_rate=.10, min_answer_groups=4)
        self.assertIsNone(report["selected_policy"])

    def test_report_files_and_no_overwrite(self):
        report, grids, details = self.run_fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results"
            write_reports(path, report, grids, details)
            self.assertEqual({p.name for p in path.iterdir()},
                             {"report.json", "policies.csv", "thresholds.csv", "source_decisions.jsonl"})
            self.assertEqual(json.loads((path / "report.json").read_text())["selected_policy"],
                             report["selected_policy"])
            self.assertEqual(len((path / "thresholds.csv").read_text().splitlines()), 16*201+1)
            self.assertEqual(len((path / "source_decisions.jsonl").read_text().splitlines()), 16*3)
            with self.assertRaises(FileExistsError):
                write_reports(path, report, grids, details)
