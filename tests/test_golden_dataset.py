"""Tests of Golden Dataset integrity; no model downloads or network."""
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.build_golden_dataset import build, load_corpora, normalize_question

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/evaluation/golden_question_bank.tsv"


class TestGoldenDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files, cls.manifest = build(ROOT, BANK)
        cls.rows = {
            split: [json.loads(line) for line in cls.files[f"data/evaluation/{split}.jsonl"].splitlines()]
            for split in ("validation", "test")
        }
        cls.groups = json.loads(cls.files["data/evaluation/query_groups.json"])
        cls.lookup = {
            (r["query_id"], r["official_corpus_version"]): r
            for records in cls.rows.values() for r in records
        }

    def test_counts_and_complete_snapshots(self):
        self.assertEqual(self.manifest["total_unique_questions"], 278)
        self.assertEqual(len(self.lookup), 834)
        self.assertEqual(len(self.rows["validation"]), 375)
        self.assertEqual(len(self.rows["test"]), 459)
        for qid in self.groups:
            self.assertEqual({v for q, v in self.lookup if q == qid}, {"v1", "v2", "v3"})

    def test_group_and_query_isolation(self):
        for key in (
            lambda r: r["query_id"],
            lambda r: normalize_question(r["query"]),
            lambda r: self.groups[r["query_id"]]["group_id"],
        ):
            self.assertFalse({key(r) for r in self.rows["validation"]} &
                             {key(r) for r in self.rows["test"]})

    def test_pilot_preserved(self):
        source = ROOT / "data/evaluation/validation.jsonl"
        pilot = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        pilot = [r for r in pilot if r["query_id"].startswith("Q-")]
        self.assertEqual(len(pilot), 33)
        for r in pilot:
            self.assertEqual(self.lookup[r["query_id"], r["official_corpus_version"]], r)
            self.assertEqual(self.groups[r["query_id"]]["split"], "validation")
        self.assertIn("299 MAD", self.lookup["Q-0001", "v1"]["reference_answer"])
        self.assertIn("249 MAD", self.lookup["Q-0001", "v3"]["reference_answer"])
        self.assertEqual(self.lookup["Q-0001", "v3"]["expected_documents"],
                         [{"document_id": "DOC-002", "version": 2}])

    def test_new_product_and_deleted_offer(self):
        for qid in ("Q-0009", "G-5g-data-01"):
            self.assertFalse(self.lookup[qid, "v1"]["answerable"])
            self.assertFalse(self.lookup[qid, "v1"]["is_ood"])
            for version in ("v2", "v3"):
                self.assertTrue(self.lookup[qid, version]["answerable"])
        for qid in ("Q-0011", "G-weekend-price-01"):
            self.assertTrue(self.lookup[qid, "v1"]["answerable"])
            row = self.lookup[qid, "v3"]
            self.assertFalse(row["answerable"])
            self.assertEqual(row["expected_documents"], [])
            self.assertIsNone(row["reference_answer"])

    def test_reference_versions_and_ood(self):
        corpora, _ = load_corpora(ROOT)
        for row in self.lookup.values():
            if not row["answerable"]:
                self.assertEqual(row["expected_documents"], [])
                self.assertIsNone(row["reference_answer"])
            if row["is_ood"]:
                self.assertFalse(row["answerable"])
                self.assertEqual(row["intent"], "UNKNOWN")
            for ref in row["expected_documents"]:
                doc = corpora[row["official_corpus_version"]][ref["document_id"]]
                self.assertEqual(doc["version"], ref["version"])

    def test_all_intents_in_both_splits(self):
        for records in self.rows.values():
            self.assertEqual(len({r["intent"] for r in records}), 27)

    def test_reproducibility_and_read_only(self):
        original = (ROOT / "data/evaluation/validation.jsonl").read_bytes()
        new, manifest = build(ROOT, BANK)
        self.assertEqual(new, self.files)
        self.assertEqual(manifest, self.manifest)
        self.assertEqual((ROOT / "data/evaluation/validation.jsonl").read_bytes(), original)
        for split in self.rows:
            self.assertEqual(hashlib.sha256(new[f"data/evaluation/{split}.jsonl"]).hexdigest(),
                             manifest[f"{split}_sha256"])

    def test_reject_modified_corpus(self):
        with tempfile.TemporaryDirectory() as d:
            temp = Path(d)
            shutil.copytree(ROOT / "data/corpus", temp / "data/corpus")
            path = temp / "data/corpus/v1/documents.jsonl"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "source hash"):
                load_corpora(temp)


if __name__ == "__main__":
    unittest.main()
