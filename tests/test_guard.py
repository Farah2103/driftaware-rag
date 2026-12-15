"""Deterministic, offline guard tests, runnable with unittest or pytest."""

import copy
import json
import unittest

from src.rag.guard import GuardValidationError, validate_context


AS_OF = "2026-02-09T00:00:00Z"
CURRENT = dict(
    document_id="DOC-002", version=2, title="Fiber internet plans",
    category="SUBSCRIPTION", language="en",
    content="Fiber 100 Mbps costs 249 MAD per month.",
    valid_from=AS_OF, valid_to=None, status="active", source="fixture",
)
UNCHANGED = dict(
    document_id="DOC-006", version=1, title="Support",
    category="CONTACT", language="en", content="Support is open daily.",
    valid_from="2026-01-05T00:00:00Z", valid_to=None,
    status="active", source="fixture",
)


def hit(doc=CURRENT, **overrides):
    result = dict(chunk_id="fixture-chunk", document_id=doc["document_id"],
                  version=doc["version"], title=doc["title"],
                  category=doc["category"], language=doc["language"],
                  text=doc["content"], corpus_version="v3", score=0.95, rank=1)
    result.update(overrides)
    return result


def guard(hits, documents=None, threshold=0.8, as_of=AS_OF):
    return validate_context(hits, [CURRENT, UNCHANGED] if documents is None else documents,
                            threshold, as_of)


class TestGuard(unittest.TestCase):
    def test_accept_valid_hit(self):
        item = hit()
        r = guard([item])
        self.assertEqual(r, dict(accepted_hits=[item], rejected_hits=[], reason=None))

    def test_stale_high_score(self):
        r = guard([hit(version=1, text="Fiber 100 Mbps costs 299 MAD per month.")])
        self.assertFalse(r["accepted_hits"])
        self.assertEqual(r["rejected_hits"][0]["reason"], "version_mismatch")

    def test_missing_document(self):
        r = guard([hit(document_id="DOC-032")])
        self.assertEqual(r["rejected_hits"][0]["reason"], "document_missing")

    def test_old_snapshot_unchanged_document_still_valid(self):
        r = guard([hit(UNCHANGED, corpus_version="v1")])
        self.assertEqual(len(r["accepted_hits"]), 1)

    def test_low_score(self):
        r = guard([hit(score=0.79)])
        self.assertEqual(r["rejected_hits"][0]["reason"], "below_threshold")

    def test_threshold_inclusive(self):
        self.assertEqual(len(guard([hit(score=0.8)])["accepted_hits"]), 1)

    def test_not_yet_valid(self):
        r = guard([hit()], as_of="2026-02-08T23:59:59Z")
        self.assertEqual(r["rejected_hits"][0]["reason"], "not_yet_valid")

    def test_end_exclusive(self):
        d = dict(CURRENT, valid_to="2026-02-10T00:00:00Z")
        self.assertEqual(len(guard([hit()], [d], as_of=AS_OF)["accepted_hits"]), 1)
        r = guard([hit()], [d], as_of=d["valid_to"])
        self.assertEqual(r["rejected_hits"][0]["reason"], "document_expired")

    def test_inactive(self):
        r = guard([hit()], [dict(CURRENT, status="retired")])
        self.assertEqual(r["rejected_hits"][0]["reason"], "document_inactive")

    def test_undeclared_content_change(self):
        r = guard([hit(text="Fiber costs 299 MAD.")])
        self.assertEqual(r["rejected_hits"][0]["reason"], "content_mismatch")

    def test_substring_chunk_accepted(self):
        self.assertEqual(len(guard([hit(text="249 MAD per month.")])["accepted_hits"]), 1)

    def test_uncalibrated_threshold(self):
        r = guard([hit(), hit(version=1)], threshold=None)
        self.assertFalse(r["accepted_hits"])
        self.assertEqual(r["reason"], "threshold_not_calibrated")
        self.assertIn("version_mismatch", r["rejected_hits"][1]["reasons"])

    def test_multiple_reasons(self):
        r = guard([hit(version=1, score=0.2)])
        self.assertEqual(r["rejected_hits"][0]["reasons"], ["version_mismatch", "below_threshold"])

    def test_invalid_thresholds(self):
        for value in (True, "0.8", 1.1, -1.1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(GuardValidationError):
                guard([hit()], threshold=value)

    def test_invalid_scores_json_safe(self):
        for value in (True, None, "0.9", float("nan"), float("inf"), 2):
            with self.subTest(value=value):
                r = guard([hit(score=value)])
                self.assertEqual(r["rejected_hits"][0]["reason"], "invalid_score")
                self.assertIsNone(r["rejected_hits"][0]["score"])
                json.dumps(r, allow_nan=False)

    def test_small_float_overshoot(self):
        self.assertEqual(len(guard([hit(score=1.0000001)], threshold=1)["accepted_hits"]), 1)

    def test_invalid_metadata(self):
        for item in (hit(version=True), hit(document_id=None), hit(chunk_id=""), hit(text="")):
            with self.subTest(item=item):
                self.assertIn("invalid_hit_metadata", guard([item])["rejected_hits"][0]["reasons"])

    def test_invalid_official_corpus(self):
        for docs in ([CURRENT, CURRENT], [dict(CURRENT, valid_from="2026-02-09")],
                     [dict(CURRENT, valid_to=AS_OF)], [dict(CURRENT, content="")]):
            with self.subTest(docs=docs), self.assertRaises(GuardValidationError):
                guard([hit()], docs)

    def test_invalid_as_of(self):
        for value in ("2026-02-09", "2026-02-09T00:00:00", "invalid"):
            with self.subTest(value=value), self.assertRaises(GuardValidationError):
                guard([hit()], as_of=value)

    def test_no_hits(self):
        self.assertEqual(guard([]), dict(accepted_hits=[], rejected_hits=[], reason="no_hits"))

    def test_empty_official_corpus(self):
        self.assertEqual(guard([hit()], [])["rejected_hits"][0]["reason"], "document_missing")

    def test_no_mutation_and_ranks(self):
        raw = [hit(version=1, rank=1), hit(UNCHANGED, rank=2), hit(rank=3)]
        official = [CURRENT, UNCHANGED]
        old = copy.deepcopy((raw, official))
        r = guard(raw, official)
        self.assertEqual([h["rank"] for h in r["accepted_hits"]], [2, 3])
        self.assertEqual((raw, official), old)
        r["accepted_hits"][0]["text"] = "modified"
        self.assertEqual((raw, official), old)


if __name__ == "__main__":
    unittest.main()
