"""Reindexation contrôlée pour uniquement les index privés d'une expérience.

Ne constitue jamais une approbation de production. Le guard reste actif.
Le service de remédiation normal conserve tous ses gates.
"""
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4


def replay_reindex(manager, repository, *, campaign_id, week, root):
    directory=Path(manager.settings.storage_dir).resolve()
    root=Path(root).resolve()
    if directory==root or root not in directory.parents or directory.name not in {"runtime","never","periodic","on_alert"}:
        raise ValueError("Experimental reindex restricted to isolated campaign runtime")
    start=perf_counter()
    old=manager.get_active_index()
    version=manager.official_version
    # build_candidate and inspect_candidate verify document/index/chunk hashes,
    # official snapshot and model compatibility.
    candidate=manager.build_candidate(version)
    manifest,_=manager.inspect_candidate(candidate["index_version"])
    manager.activate_candidate(candidate["index_version"],
        expected_old_index_version=old["index_version"],expected_manifest=manifest)
    result=dict(schema_version=1,remediation_id="REM-"+uuid4().hex,campaign_id=campaign_id,week=week,
        status="applied",reason="isolated_experimental_replay_only",activation_scope="isolated_experiment",
        production_approved=False,quality_gates_evaluated=False,gates={},before=None,after=None,
        old_index_version=old["index_version"],candidate_index_version=candidate["index_version"],
        official_corpus_version=version,duration_ms=(perf_counter()-start)*1000,
        timestamp=datetime.now(timezone.utc).isoformat())
    repository.save_remediation(result)
    return result
