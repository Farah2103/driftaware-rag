"""Build the version-aware NovaTel Golden Dataset in a staging directory.

Python 3.10+ standard library only. No model, Bitext response, or retrieval
score is used to set the labels. Corpus files and pilot rows are read-only.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


SNAPSHOTS = {
    "v1": (1, "baseline", "2026-01-05T00:00:00Z", 34,
           "ddcc839c7dac9c7df8d114025aada6f52b7fd8c4d9d9c31446be9b773146464d"),
    "v2": (4, "new_product", "2026-01-26T00:00:00Z", 37,
           "8d879ab6a15ab2dc3830fcd0e1649eae3cb1161bb263d1c39e58d1273bc7d552"),
    "v3": (6, "stale_corpus", "2026-02-09T00:00:00Z", 36,
           "636529fd0002a3af001e4b782ccdd09964a38be77afa871e00e48f7a8266e590"),
}
CATEGORIES = {
    "BILLING": "dispute_invoice invoices",
    "COMPLAINTS": "get_compensation report_poor_signal_coverage report_problem",
    "CONSUMPTION": "check_excess_data_charges check_usage set_usage_limits",
    "CONTACT": "customer_service human_agent",
    "PAYMENT": "check_mobile_payments payment_methods pay schedule_payments",
    "SERVICES": "activate_call_management_services activate_phone activate_roaming check_signal_coverage deactivate_call_management_services deactivate_phone install_internet",
    "SUBSCRIPTION": "cancel_plan change_plan change_provider check_cancellation_fee sign_up_for_plan",
    "UNKNOWN": "UNKNOWN",
}
CATEGORY = {intent: cat for cat, intents in CATEGORIES.items() for intent in intents.split()}
PILOT_GROUPS = [
    "fiber-100-price", "mobile-plus-data", "dispute-deadline", "extra-data-rate",
    "card-payment", "support-hours", "fiber-installation-fee",
    "network-information", "5g-price", "ood-cake", "weekend-data",
]
PILOT_IDS = {f"Q-{i:04d}": group for i, group in enumerate(PILOT_GROUPS, 1)}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                   for row in rows).encode("utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize_question(text):
    return re.sub(r"[^\w]+", " ", text.casefold()).strip()


def load_corpora(root):
    corpora, hashes = {}, {}
    for version, (_, _, date, count, semantic_hash) in SNAPSHOTS.items():
        folder = root / "data/corpus" / version
        path = folder / "documents.jsonl"
        raw = path.read_bytes()
        manifest = read_json(folder / "manifest.json")
        docs = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        require(manifest["documents_sha256"].lower() == sha(raw),
                f"{version}: source hash differs from manifest")
        require(manifest["corpus_version"] == version and manifest["effective_at"] == date
                and manifest["document_count"] == count == len(docs),
                f"{version}: unexpected snapshot/date/document count")
        normalized = json.dumps(docs, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        require(sha(normalized) == semantic_hash,
                f"{version}: corpus content differs from the annotated source; review labels before rebuilding")
        corpora[version] = {d["document_id"]: d for d in docs}
        hashes[version] = {"documents_sha256": sha(raw), "canonical_documents_sha256": semantic_hash}
    return corpora, hashes


def parse_bank(path):
    groups = []
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("|")
        require(len(fields) == 7, f"Bank line {number}: expected 7 fields")
        group, split, intent, topic, refs, evidence, queries = fields
        require(group not in seen, f"Duplicate bank group: {group}")
        seen.add(group)
        require(split in ("validation", "test") and intent in CATEGORY and topic,
                f"Bank line {number}: invalid metadata")
        documents = [] if refs == "-" else refs.split(",")
        require(len(set(documents)) == len(documents), f"Duplicate refs in {group}")
        require(bool(documents) == (evidence != "-"), f"Inconsistent evidence in {group}")
        require(intent != "UNKNOWN" or not documents, f"OOD group cannot cite docs: {group}")
        questions = queries.split("~")
        require(len(questions) >= 1 and all(q.strip() for q in questions), f"Empty question: {group}")
        groups.append(dict(group_id=group, split=split, intent=intent, topic=topic,
                           documents=documents, evidence=None if evidence == "-" else evidence,
                           questions=questions))
    return groups


def _base_row(qid, query, intent, topic, version):
    week, scenario, date, _, _ = SNAPSHOTS[version]
    return dict(query_id=qid, query=query, language="en", intent=intent,
                category=CATEGORY[intent], topic=topic, is_ood=intent == "UNKNOWN",
                week=week, timestamp=date[:10] + "T10:00:00Z", scenario=scenario,
                official_corpus_version=version)


def build(root, bank_path):
    corpora, hashes = load_corpora(root)
    eval_dir = root / "data/evaluation"
    mapping = read_json(eval_dir / "intent_document_map.json")
    require(set(mapping) == set(CATEGORY) - {"UNKNOWN"}, "Intent map does not have 26 expected labels")
    require(all(isinstance(ids, list) and ids for ids in mapping.values()), "Invalid candidate document map")
    groups = parse_bank(bank_path)

    # Retain the exact pilot IDs and prior annotations, even on rerun after install.
    pilot = [row for row in read_jsonl(eval_dir / "validation.jsonl") if row.get("query_id") in PILOT_IDS]
    require(len(pilot) == 33 and {(r["query_id"], r["official_corpus_version"]) for r in pilot}
            == {(qid, v) for qid in PILOT_IDS for v in SNAPSHOTS},
            "Expected the 11 original pilot questions annotated across all three snapshots")
    rows = {"validation": list(pilot), "test": []}
    group_meta = {qid: {"split": "validation", "group_id": group, "origin": "pilot"}
                  for qid, group in PILOT_IDS.items()}

    for group in groups:
        gid, split = group["group_id"], group["split"]
        if gid in PILOT_GROUPS:
            require(split == "validation", f"Pilot group must remain in validation: {gid}")
        # The intent map contains candidates, not exhaustive relevance judgments.
        for doc_id in group["documents"]:
            require(any(doc_id in docs for docs in corpora.values()), f"{gid}: unknown reference")
        for i, query in enumerate(group["questions"], 1):
            # Stable IDs: independent of bank order or random split.
            qid = f"G-{gid}-{i:02d}"
            require(qid not in group_meta, f"Duplicate query ID: {qid}")
            group_meta[qid] = {"split": split, "group_id": gid, "origin": "authored"}
            for version, docs in corpora.items():
                present = [doc_id in docs for doc_id in group["documents"]]
                require(not any(present) or all(present), f"{gid}/{version}: mixed source availability needs review")
                expected, answer = [], None
                if present and all(present):
                    answer = group["evidence"]
                    for doc_id in group["documents"]:
                        doc = docs[doc_id]
                        require(answer in doc["content"],
                                f"{gid}/{version}/{doc_id}: annotation evidence not present: {answer}")
                        expected.append({"document_id": doc_id, "version": doc["version"]})
                row = _base_row(qid, query, group["intent"], group["topic"], version)
                row.update(expected_documents=expected, answerable=bool(expected), reference_answer=answer)
                rows[split].append(row)

    # Validate keys, per-snapshot references, metadata and split isolation.
    query_by_id, normalized_to_id, all_keys, split_by_group, split_by_id = {}, {}, set(), {}, {}
    required = set(_base_row("id", "query", "UNKNOWN", "topic", "v1")) | {
        "expected_documents", "answerable", "reference_answer"}
    counts = {}
    for split, records in rows.items():
        records.sort(key=lambda r: (r["query_id"], r["official_corpus_version"]))
        for r in records:
            require(set(r) == required, f"Annotation schema mismatch: {r.get('query_id')}")
            qid, version = r["query_id"], r["official_corpus_version"]
            key = (qid, version)
            require(key not in all_keys, f"Duplicate annotation: {key}")
            all_keys.add(key)
            require(qid not in split_by_id or split_by_id[qid] == split, f"Query ID leakage: {qid}")
            split_by_id[qid] = split
            gid = group_meta[qid]["group_id"]
            require(gid not in split_by_group or split_by_group[gid] == split, f"Group leakage: {gid}")
            split_by_group[gid] = split
            require(qid not in query_by_id or query_by_id[qid] == r["query"], f"Inconsistent query: {qid}")
            query_by_id[qid] = r["query"]
            norm = normalize_question(r["query"])
            require(norm not in normalized_to_id or normalized_to_id[norm] == qid,
                    f"Duplicate normalized query: {r['query']}")
            normalized_to_id[norm] = qid
            require(r["category"] == CATEGORY.get(r["intent"]) and r["is_ood"] == (r["intent"] == "UNKNOWN"),
                    f"Invalid taxonomy: {qid}")
            require(type(r["answerable"]) is bool and r["answerable"] == bool(r["expected_documents"])
                    == (r["reference_answer"] is not None), f"Inconsistent answerability: {key}")
            require(not r["is_ood"] or not r["answerable"], f"OOD annotated answerable: {key}")
            if r["answerable"]:
                require(isinstance(r["reference_answer"], str) and r["reference_answer"].strip(),
                        f"Empty reference answer: {key}")
            require(r["language"] == "en", f"Unexpected language: {key}")
            require(r["week"] == SNAPSHOTS[version][0] and r["scenario"] == SNAPSHOTS[version][1]
                    and r["timestamp"] == SNAPSHOTS[version][2][:10] + "T10:00:00Z",
                    f"Wrong simulated context: {key}")
            for ref in r["expected_documents"]:
                doc = corpora[version].get(ref["document_id"])
                require(doc is not None and doc["version"] == ref["version"],
                        f"Invalid official document reference: {key}/{ref}")
        unique = {r["query_id"]: r for r in records}
        require(len(records) == 3 * len(unique), f"Missing per-snapshot rows: {split}")
        counts[split] = {
            "unique_questions": len(unique), "annotations": len(records),
            "question_groups": len({group_meta[q]["group_id"] for q in unique}),
            "questions_by_intent": dict(sorted(Counter(r["intent"] for r in unique.values()).items())),
            "by_snapshot": {
                v: {
                    "annotations": sum(r["official_corpus_version"] == v for r in records),
                    "answerable": sum(r["official_corpus_version"] == v and r["answerable"] for r in records),
                    "in_domain_unanswerable": sum(r["official_corpus_version"] == v and not r["answerable"] and not r["is_ood"] for r in records),
                    "ood": sum(r["official_corpus_version"] == v and r["is_ood"] for r in records),
                } for v in SNAPSHOTS
            },
        }

    require(200 <= len(query_by_id) <= 300, "Distinct question count outside contract target")
    for split, records in rows.items():
        require({r["intent"] for r in records} == set(CATEGORY),
                f"{split}: not all 26 intents and UNKNOWN are represented")
    validation_ids = {r["query_id"] for r in rows["validation"]}
    test_ids = {r["query_id"] for r in rows["test"]}
    require(not validation_ids & test_ids, "Split overlap")

    files = {f"data/evaluation/{split}.jsonl": jsonl(records) for split, records in rows.items()}
    files["data/evaluation/query_groups.json"] = json_bytes(dict(sorted(group_meta.items())))
    # Evidence and answerability need a human review; no automatic approval.
    manifest = dict(
        schema_version=1, purpose="version_aware_golden_dataset",
        corpus_versions=list(SNAPSHOTS),
        total_unique_questions=len(query_by_id),
        total_annotations=len(all_keys),
        split_rule="manual group-level assignment; all previously used pilot questions validation only",
        counts=counts, source_corpora=hashes,
        validation_sha256=sha(files["data/evaluation/validation.jsonl"]),
        test_sha256=sha(files["data/evaluation/test.jsonl"]),
        query_groups_sha256=sha(files["data/evaluation/query_groups.json"]),
        question_bank_sha256=sha(bank_path.read_bytes()),
        intent_document_map_sha256=sha((eval_dir/"intent_document_map.json").read_bytes()),
        provenance=dict(source="novatel_synthetic",
                        taxonomy_source="https://huggingface.co/datasets/bitext/Bitext-telco-llm-chatbot-training-dataset",
                        taxonomy_attribution="Bitext Innovations (2024)",
                        taxonomy_license="CDLA-Sharing-1.0",
                        bitext_responses_used=False,
                        creation_method="Original synthetic questions authored from fictional corpus, AI-assisted drafting; no Bitext responses or retrieval scores used",
                        human_review_status="pending"),
    )
    files["data/evaluation/manifest.json"] = json_bytes(manifest)
    return files, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True,
                        help="Staging directory outside the repository")
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    require((root/"docs/CONTRACT.md").is_file(), "Run from repo root with docs/CONTRACT.md")
    require(out != root and root not in out.parents, "Use a staging directory outside repository")
    bank = root/"data/evaluation/golden_question_bank.tsv"
    files, manifest = build(root, bank)
    for path, data in files.items():
        p = out/path
        require(not p.exists() or p.read_bytes() == data, f"Different staged file already exists: {p}")
    for path, data in files.items():
        p = out/path
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_bytes(data)
        print("OK", path)
    for split, stats in manifest["counts"].items():
        print(f"{split}: {stats['unique_questions']} questions | {stats['annotations']} annotations")
    print(f"Total: {manifest['total_unique_questions']} unique questions | {manifest['total_annotations']} annotations")
    print("Integrity and split checks: OK | Human review pending | Repository data unchanged")


if __name__ == "__main__":
    main()
