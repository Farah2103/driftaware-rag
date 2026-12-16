"""Windows CSV round-trip regression without loosening evidence integrity."""

import unittest
from src.evaluation.human_review import FIELDS, summarize_review


class ReviewLineEndingTests(unittest.TestCase):
    def test_crlf_is_equivalent_to_lf_but_content_is_not(self):
        original = dict.fromkeys(FIELDS, "")
        original.update(query_id="Q1", official_corpus_version="v3", actual_chunk_id="C",
                        automatic_outcome="relevant_source", annotation_answerable="yes",
                        expected_source_text="source one\n\nsource two")
        edited = dict(original, expected_source_text="source one\r\n\r\nsource two",
                      annotation_verdict="valid", answer_verdict="correct")
        self.assertEqual(summarize_review([original], [edited])["status"], "human_review_completed")
        edited["expected_source_text"] += " changed"
        with self.assertRaises(ValueError):
            summarize_review([original], [edited])
