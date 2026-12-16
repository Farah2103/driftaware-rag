"""Contrôle du mode diagnostic sans réseau ni modèle."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts import run_simulation
from src.rag.guard import validate_context


class PreflightTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        for name in ("processed/train.csv", "processed/validation.csv",
                     "evaluation/manifest.json", "evaluation/query_groups.json",
                     "evaluation/validation.jsonl", "corpus/v1/manifest.json",
                     "corpus/v1/documents.jsonl"):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.settings = SimpleNamespace(data_dir=root, retrieval_threshold=None)
        self.scenarios = [dict(split="validation", bitext_fraction=1,
                               official_corpus_version="v1")]
        for mock in (patch.object(run_simulation, "load_science"),
                     patch.object(run_simulation, "load_thresholds", return_value={"test": True}),
                     patch.object(run_simulation.importlib.util, "find_spec", return_value=object())):
            mock.start()
            self.addCleanup(mock.stop)

    def test_missing_threshold_still_blocks_standard_campaign(self):
        errors = run_simulation.check_inputs(self.settings, self.scenarios)
        self.assertTrue(any("retrieval_threshold" in error for error in errors))

    def test_diagnostic_allows_only_missing_threshold(self):
        self.assertEqual(run_simulation.check_inputs(
            self.settings, self.scenarios, diagnostic=True), [])
        (self.settings.data_dir / "processed/train.csv").unlink()
        errors = run_simulation.check_inputs(self.settings, self.scenarios, diagnostic=True)
        self.assertTrue(any("train.csv" in error for error in errors))

    def test_null_guard_never_accepts_a_source(self):
        doc = dict(document_id="D1", version=1, status="active",
                   valid_from="2026-01-01T00:00:00Z", valid_to=None, content="Fact.")
        hit = dict(document_id="D1", version=1, chunk_id="C1", text="Fact.", score=.99)
        result = validate_context([hit], [doc], None, "2026-02-01T00:00:00Z")
        self.assertEqual(result["accepted_hits"], [])
