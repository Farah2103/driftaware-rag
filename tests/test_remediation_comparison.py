import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

from src.monitoring.remediation_comparison import (
    Runtime, compare_policies, policy_trigger,
)


class FakeManager:
    def __init__(self):
        self.remediation_lock = RLock()
        self.index = "idx-v1"
        self.version = "v1"

    def get_active_index(self):
        return {"index_version": self.index}

    def set_official_version(self, version):
        self.version = version


class FakeService:
    def __init__(self, manager):
        self.manager = manager

    def reindex(self, version, **kwargs):
        self.manager.index = "idx-" + version
        return {"status": "applied"}

    def run_for_alerts(self, alerts, **kwargs):
        return self.reindex(self.manager.version)


class FakeRuntime:
    def __init__(self, source, directory, policy):
        pass

    @contextmanager
    def open(self):
        manager = FakeManager()
        yield Runtime(manager, None, FakeService(manager), None)


class ComparisonTests(unittest.TestCase):
    def test_triggers(self):
        self.assertFalse(policy_trigger("never", week=3, period=2, alerts=[]))
        self.assertTrue(policy_trigger("periodic", week=3, period=2, alerts=[]))
        self.assertFalse(policy_trigger("on_alert", week=2, period=2,
                                        alerts=[{"code": "QUERY_DRIFT"}]))
        self.assertFalse(policy_trigger("on_alert", week=2, period=2,
                                        alerts=[{"code": "CORPUS_STALE", "status": "resolved"}]))

    def test_isolation_and_same_traffic(self):
        source = FakeManager()
        weeks = [{"week": 1, "official_version": "v1", "traffic": ["a"]},
                 {"week": 2, "official_version": "v2", "traffic": ["b"]},
                 {"week": 3, "official_version": "v2", "traffic": ["c"]}]

        def replay(runtime, week, phase, campaign_id, seed):
            alerts = ([{"code": "CORPUS_STALE"}] if
                      runtime.manager.get_active_index()["index_version"] != "idx-" + week["official_version"]
                      else [])
            week["traffic"].append("local mutation")
            return {"alerts": alerts, "metrics": {"count": 1}}

        with tempfile.TemporaryDirectory() as tmp:
            report = compare_policies(weeks, source_manager=source, replay_week=replay,
                                      output_dir=tmp, campaign_id="test", runtime_factory=FakeRuntime)
            self.assertTrue((Path(tmp) / "test" / "report.json").is_file())
            json.dumps(report, allow_nan=False)
        self.assertEqual(source.index, "idx-v1")
        self.assertEqual(weeks[0]["traffic"], ["a"])
        policies = report["policies"]
        self.assertEqual(policies["never"]["summary"]["applied"], 0)
        self.assertEqual(policies["on_alert"]["summary"]["applied"], 1)
        self.assertEqual(policies["periodic"]["summary"]["applied"], 1)
        self.assertEqual(policies["never"]["weeks"][1]["traffic_sha256"],
                         policies["on_alert"]["weeks"][1]["traffic_sha256"])

    def test_invalid_weeks(self):
        with self.assertRaises(ValueError):
            compare_policies([{"week": 2, "official_version": "v1", "traffic": []}],
                             source_manager=FakeManager(), replay_week=None, output_dir="unused")
