"""Review evidence, manual judgments and CSV roundtrip without models or test split."""

import copy
import tempfile
import unittest
from pathlib import Path

from scripts.review_rag_answers import read_csv, write_csv
from src.evaluation.human_review import build_review_rows, summarize_review

DATE = "2026-02-09T00:00:00Z"


def doc(id_, text):
    return {"document_id": id_, "version": 1, "content": text, "status": "active",
            "valid_from": DATE, "valid_to": None}


def chunk(d):
    return {"document_id": d["document_id"], "version": d["version"],
            "chunk_id": d["document_id"]+"-chunk", "text": d["content"]}


def label(qid, expected=None):
    return {"query_id": qid, "official_corpus_version": "v3", "query": "Question "+qid,
            "timestamp": DATE, "answerable": expected is not None,
            "expected_documents": [] if expected is None else [
                {"document_id": expected["document_id"], "version": expected["version"]}],
            "reference_answer": expected["content"] if expected else None}


class HumanReviewTests(unittest.TestCase):
    def setUp(self):
        a, b = doc("A", "Fiber 299 MAD"), doc("B", "Mobile 49 MAD")
        self.docs = [a, b]
        self.chunks = [chunk(d) for d in self.docs]
        self.labels = [label("Q1", a), label("Q2"), label("Q3", b), label("Q4")]
        self.groups = {q["query_id"]: "G"+q["query_id"] for q in self.labels}
        self.expected = {("Q1", "v3"): "A-chunk", ("Q2", "v3"): "B-chunk",
                         ("Q3", "v3"): None, ("Q4", "v3"): None}
        self.pipeline = {
            "split": "validation", "status": "pipeline_validation_passed", "n_annotations": 4,
            "n_technical_errors": 0, "n_replay_mismatches": 0, "gates": {"technical_success": True},
            "decisions": [{"query_id": k[0], "official_corpus_version": k[1], "status": "ok",
                           "matches_replay": True, "actual_chunk_id": cid, "expected_chunk_id": cid,
                           "abstention_reason": None if cid else "reranking_margin_not_met"}
                          for k, cid in self.expected.items()],
            "source_metrics": {"n_emitted": 2, "n_relevant_source_answers": 1, "n_wrong_source_answers": 1,
                               "n_wrong_unanswerable_answers": 1, "n_answered_groups": 2,
                               "wrong_source_rate": .5, "correct_source_coverage": .5},
        }

    def rows(self):
        return build_review_rows(self.labels, self.groups, self.docs, self.chunks,
                                 self.pipeline, self.expected)

    def completed(self):
        rows = self.rows()
        for r in rows:
            r["annotation_verdict"] = "valid"
            r["answer_verdict"] = {
                "relevant_source": "correct", "wrong_source": "incorrect",
                "unnecessary_abstention": "unnecessary", "appropriate_abstention": "appropriate",
            }[r["automatic_outcome"]]
            if r["answer_verdict"] in ("incorrect", "unnecessary"):
                r["notes"] = "Manual fixture explanation"
        return rows

    def test_prioritizes_errors_and_reconstructs_fallback(self):
        rows = self.rows()
        self.assertEqual([r["query_id"] for r in rows], ["Q2", "Q3", "Q1", "Q4"])
        self.assertEqual(rows[0]["actual_answer"], "Mobile 49 MAD")
        self.assertEqual(rows[2]["expected_source_text"], "A v1: Fiber 299 MAD")
        self.assertTrue(all(r["annotation_verdict"] == "" for r in rows))
        self.assertIn("do not have a verified source", rows[1]["actual_answer"])

    def test_review_pending_until_all_rows_personally_checked(self):
        rows = self.rows()
        report = summarize_review(rows, rows)
        self.assertEqual(report["n_pending"], 4)
        self.assertEqual(report["status"], "review_pending")
        self.assertIsNone(report["manual_full_correctness_rate_reviewed_emitted"])
        self.assertFalse(report["deployment_approved"])

    def test_completed_review_does_not_approve_deployment(self):
        report = summarize_review(self.rows(), self.completed())
        self.assertEqual(report["status"], "human_review_completed")
        self.assertEqual(report["manual_full_correctness_rate_reviewed_emitted"], .5)
        self.assertEqual(report["automatic_correct_abstention_rate"], .5)
        self.assertEqual(len(report["findings"]), 2)
        self.assertFalse(report["golden_dataset_modified"])
        self.assertFalse(report["deployment_approved"])

    def test_annotation_errors_block_review_completion(self):
        edited = self.completed()
        edited[0]["annotation_verdict"] = "invalid"
        report = summarize_review(self.rows(), edited)
        self.assertEqual(report["status"], "annotation_or_answer_review_required")

    def test_uncertain_emitted_counted_in_denominator(self):
        edited = self.completed()
        edited[0]["answer_verdict"] = "uncertain"
        result = summarize_review(self.rows(), edited)
        self.assertEqual(result["n_reviewed_emitted"], 2)
        self.assertEqual(result["manual_full_correctness_rate_reviewed_emitted"], .5)
        self.assertEqual(result["status"], "annotation_or_answer_review_required")

    def test_tampering_missing_and_duplicate_rows_refused(self):
        rows = self.rows()
        edited = self.completed()
        modified = copy.deepcopy(edited)
        modified[0]["actual_answer"] = "A fake answer"
        for invalid in (modified, edited[1:], edited+[edited[0]]):
            with self.subTest(invalid=len(invalid)), self.assertRaises(ValueError):
                summarize_review(rows, invalid)

    def test_wrong_verdict_and_missing_notes_refused(self):
        edited = self.completed()
        edited[0]["notes"] = ""
        with self.assertRaises(ValueError):
            summarize_review(self.rows(), edited)
        edited = self.completed()
        edited[1]["answer_verdict"] = "correct"  # abstention needs an abstention verdict
        with self.assertRaises(ValueError):
            summarize_review(self.rows(), edited)

    def test_changed_replay_or_metrics_refused(self):
        incorrect = dict(self.expected, **{})
        incorrect[("Q2", "v3")] = "A-chunk"
        with self.assertRaises(ValueError):
            build_review_rows(self.labels, self.groups, self.docs, self.chunks, self.pipeline, incorrect)
        self.pipeline["source_metrics"]["n_wrong_source_answers"] = 0
        with self.assertRaises(ValueError):
            self.rows()

    def test_stale_citation_refused(self):
        self.docs[1]["status"] = "inactive"
        with self.assertRaises(ValueError):
            self.rows()

    def test_csv_roundtrip(self):
        rows = self.completed()
        rows[0]["notes"] = "Premier constat; deuxième constat\njustification"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"review.csv"
            write_csv(path, rows)
            self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
            self.assertEqual(read_csv(path), rows)
            with self.assertRaises(FileExistsError):
                write_csv(path, rows)

    def test_formula_like_query_is_escaped(self):
        self.labels[0]["query"] = "=1+2"
        row = next(r for r in self.rows() if r["query_id"] == "Q1")
        self.assertEqual(row["query"], "'=1+2")
