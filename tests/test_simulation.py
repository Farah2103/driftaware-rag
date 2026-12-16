"""Tests hors réseau des scénarios et du trafic simulé."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.simulation.scenarios import load_scenarios
from src.simulation.traffic_generator import build_rag_context, generate_traffic

ROOT = Path(__file__).resolve().parents[1]


def write_fixture(data_dir):
    folder = data_dir / "evaluation"
    folder.mkdir(parents=True)
    # Les questions et références sont uniquement des fixtures de test.
    specs = [
        ("N1", "How much is fiber?", "fiber", "sign_up_for_plan", "SUBSCRIPTION"),
        ("N2", "What is the fiber price?", "fiber", "sign_up_for_plan", "SUBSCRIPTION"),
        ("N3", "My network is down", "network", "report_problem", "COMPLAINTS"),
        ("P1", "What is the 5G allowance?", "5g", "check_usage", "CONSUMPTION"),
        ("S1", "What is the monthly fee?", "billing", "invoices", "BILLING"),
    ]
    rows, groups = [], {}
    for qid, query, topic, intent, category in specs:
        groups[qid] = {"split": "validation", "group_id": "fiber" if qid in {"N1", "N2"} else qid}
        for v in ("v1", "v2", "v3"):
            answerable = not (qid == "P1" and v == "v1")
            version = 2 if qid == "S1" and v == "v3" else 1
            docs = [{"document_id": "DOC-" + ("F" if qid == "N2" else qid),
                     "version": version}] if answerable else []
            if qid == "N1":
                docs = [{"document_id": "DOC-F", "version": 1}]
            rows.append(dict(query_id=qid, query=query, language="en", intent=intent,
                             category=category, topic=topic, is_ood=False,
                             expected_documents=docs, answerable=answerable,
                             reference_answer=("new fee" if version == 2 else "old fact")
                             if answerable else None, official_corpus_version=v))
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    group_raw = json.dumps(groups).encode()
    (folder / "validation.jsonl").write_bytes(raw)
    (folder / "query_groups.json").write_bytes(group_raw)
    (folder / "manifest.json").write_text(json.dumps({
        "validation_sha256": hashlib.sha256(raw).hexdigest(),
        "query_groups_sha256": hashlib.sha256(group_raw).hexdigest(),
    }), encoding="utf-8")


class TestSimulationTraffic(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "data"
        write_fixture(self.data)
        scenarios = load_scenarios(ROOT / "configs/scenarios.yaml")
        self.scenarios = {s["code"]: dict(s, data_dir=str(self.data)) for s in scenarios}

    def traffic(self, code, seed=42, n=50, **changes):
        return generate_traffic(dict(self.scenarios[code], **changes), seed=seed, n_queries=n)

    def test_eight_weeks_and_modes(self):
        self.assertEqual([s["week"] for s in self.scenarios.values()], list(range(1, 9)))
        self.assertEqual(self.scenarios["llm_outage"]["requested_mode"], "offline")
        self.assertTrue(self.scenarios["llm_outage"]["simulate_provider_failure"])

    def test_reproducible(self):
        for code in self.scenarios:
            self.assertEqual(self.traffic(code), self.traffic(code))
        self.assertNotEqual(self.traffic("baseline", seed=1), self.traffic("baseline", seed=2))

    def test_product_and_stale_replays(self):
        for before, after in (("new_product", "product_remediation"),
                              ("stale_corpus", "corpus_remediation")):
            left, right = self.traffic(before), self.traffic(after)
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                for key in ("query_id", "query", "official_corpus_version",
                            "expected_documents", "answerable", "reference_answer"):
                    self.assertEqual(a[key], b[key])
                self.assertNotEqual(a["week"], b["week"])
        self.assertEqual({r["query_id"] for r in self.traffic("new_product")}, {"P1"})
        self.assertEqual({r["query_id"] for r in self.traffic("stale_corpus")}, {"S1"})

    def test_lexical_uses_grouped_paraphrases(self):
        base, lexical = self.traffic("baseline"), self.traffic("lexical_drift")
        self.assertTrue(any(a["query"] != b["query"] for a, b in zip(base, lexical)))
        for a, b in zip(base, lexical):
            for key in ("intent", "category", "expected_documents", "answerable",
                        "reference_answer"):
                self.assertEqual(a[key], b[key])

    def test_network_increase(self):
        rows = self.traffic("intent_drift", intensity=1)
        self.assertEqual({r["intent"] for r in rows}, {"report_problem"})

    def test_unannotated_bitext_and_no_label_leak(self):
        folder = self.data / "processed"
        folder.mkdir()
        (folder / "validation.csv").write_text(
            "query_id,query,category,intent,group_id\n"
            "B1,Please show my invoice,BILLING,invoices,BG1\n", encoding="utf-8")
        row = self.traffic("baseline", n=1, bitext_fraction=1)[0]
        for key in ("expected_documents", "answerable", "reference_answer", "is_ood"):
            self.assertIsNone(row[key])
        context = build_rag_context(row, campaign_id="C1", request_id="R1")
        self.assertEqual(set(context), {"campaign_id", "request_id", "query_id", "week",
                                        "scenario", "timestamp", "official_corpus_version"})
        self.assertNotIn("query", context)
        self.assertNotIn("intent", context)
        self.assertNotIn("expected_documents", context)

    def test_missing_data_and_bad_inputs_fail_explicitly(self):
        with self.assertRaises(FileNotFoundError):
            self.traffic("baseline", bitext_fraction=0.5)
        for n in (0, 1001, True):
            with self.assertRaises(ValueError):
                self.traffic("baseline", n=n)
        with self.assertRaises(ValueError):
            self.traffic("baseline", intensity=1.2)
        with self.assertRaises(ValueError):
            self.traffic("baseline", split="train")
        path = self.data / "evaluation/validation.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.traffic("baseline")


if __name__ == "__main__":
    unittest.main()
