"""Tests unitaires du split groupé de Farah."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.split import COLUMNS, prepare_groups, run_split, split_groups


def sample() -> pd.DataFrame:
    """Créer des requêtes synthétiques pour les tests uniquement."""
    words = [
        "roaming", "invoice", "fiber", "password", "coverage", "refund",
        "voucher", "contract", "sim", "router", "payment", "balance",
        "mobile", "activation", "service", "recharge", "account", "support",
        "subscription", "network", "cancel", "transfer", "details", "plan",
    ]
    return pd.DataFrame([
        {"instruction": f"Question {word} number {i}?", "category": "TELCO",
         "intent": f"intent_{i % 3}", "tags": "tag", "response": "Not a feature"}
        for i, word in enumerate(words)
    ])


class SplitTests(unittest.TestCase):
    def test_text_schema_and_duplicates(self):
        df = sample()
        duplicate = df.iloc[[0]].copy()
        result = prepare_groups(pd.concat([df, duplicate], ignore_index=True))
        self.assertEqual(list(result.columns), COLUMNS)
        self.assertEqual(len(result), len(df))
        self.assertIn(df.iloc[0]["instruction"].casefold(),
                      result["query"].str.casefold().tolist())
        self.assertTrue(result["query_id"].is_unique)

    def test_variants_are_kept_in_same_group(self):
        df = sample()
        variant = df.iloc[[0]].copy()
        variant["instruction"] = variant["instruction"].str.upper()
        result = prepare_groups(pd.concat([df, variant], ignore_index=True))
        self.assertEqual(len(result), len(df) + 1)
        self.assertTrue(result["query_id"].is_unique)
        queries = [df.iloc[0]["instruction"], variant.iloc[0]["instruction"]]
        self.assertEqual(result.set_index("query").loc[queries, "group_id"].nunique(), 1)
        parts = split_groups(result)
        self.assertEqual(sum(bool(set(queries) & set(p["query"])) for p in parts.values()), 1)

    def test_near_and_existing_groups(self):
        df = sample().iloc[:4].copy()
        df["instruction"] = [
            "Please activate my mobile data roaming service now",
            "Please activate my mobile data roaming service today",
            "Unrelated request for an invoice",
            "I lost my account password",
        ]
        df["group_id"] = ["old", "", "", "old"]
        result = prepare_groups(df, similarity=0.75).set_index("query")
        ids = [result.loc[q, "group_id"] for q in df["instruction"]]
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(ids[0], ids[3])
        self.assertNotEqual(ids[0], ids[2])

    def test_disjoint_reproducible_and_all_rows(self):
        prepared = prepare_groups(sample())
        a = split_groups(prepared, seed=42)
        b = split_groups(prepared, seed=42)
        seen = set()
        for name in ("train", "validation", "test"):
            pd.testing.assert_frame_equal(a[name], b[name])
            current = set(a[name]["group_id"])
            self.assertFalse(seen & current)
            seen.update(current)
        self.assertEqual(sum(map(len, a.values())), len(prepared))
        self.assertEqual(seen, set(prepared["group_id"]))

    def test_conflicting_labels_fail(self):
        df = sample().iloc[[0, 0]].copy()
        df.iloc[1, df.columns.get_loc("intent")] = "other"
        with self.assertRaises(ValueError):
            prepare_groups(df)

    def test_existing_ids_and_original_text(self):
        df = sample().rename(columns={"instruction": "query"})
        df["query_id"] = [f"Q-{i}" for i in range(len(df))]
        result = prepare_groups(df).set_index("query_id")
        for row in df.itertuples():
            self.assertEqual(result.loc[row.query_id, "query"], row.query)

    def test_invalid_groups_fail(self):
        df = pd.DataFrame({"group_id": ["a", "", "b"], "intent": ["x", "x", "x"]})
        with self.assertRaises(ValueError):
            split_groups(df)

    def test_manifest_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "raw.csv"
            sample().to_csv(source, index=False)
            out = root / "processed"
            manifest = run_split(source, out)
            stored = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest, stored)
            self.assertEqual(stored["source_sha256"],
                             hashlib.sha256(source.read_bytes()).hexdigest())
            for name, info in stored["splits"].items():
                data = (out / f"{name}.csv").read_bytes()
                self.assertEqual(info["sha256"], hashlib.sha256(data).hexdigest())
                self.assertEqual(info["rows"], len(pd.read_csv(out / f"{name}.csv")))

    def test_source_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "train.csv"
            sample().to_csv(source, index=False)
            with self.assertRaises(ValueError):
                run_split(source, Path(tmp))

    def test_response_does_not_affect_grouping(self):
        df = sample()
        altered = df.copy()
        altered["response"] = "A completely different response"
        a = prepare_groups(df).set_index("query")
        b = prepare_groups(altered).set_index("query")
        pd.testing.assert_series_equal(a["group_id"], b["group_id"])
        pd.testing.assert_series_equal(a["query_id"], b["query_id"])


if __name__ == "__main__":
    unittest.main()
