"""Read-only audit of validated deterministic answers and explicit human review."""

from collections import Counter
from datetime import datetime

from src.evaluation._common import index_truth, join_key, pair, ratio
from src.llm.fallback import generate_fallback

EVIDENCE_FIELDS = (
    "priority", "query_id", "official_corpus_version", "group_id", "query",
    "annotation_answerable", "reference_answer", "expected_documents",
    "expected_source_text", "actual_chunk_id", "actual_document", "actual_answer",
    "abstention_reason", "automatic_outcome",
)
MANUAL_FIELDS = ("annotation_verdict", "answer_verdict", "notes")
FIELDS = EVIDENCE_FIELDS + MANUAL_FIELDS


def _utc(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset().total_seconds() != 0:
        raise ValueError("Expected UTC timestamp")
    return parsed


def _active(doc, when):
    return (doc["status"] == "active" and _utc(doc["valid_from"]) <= when
            and (doc["valid_to"] is None or when < _utc(doc["valid_to"])))


def _cell(value):
    # Exact CSV serialization; prevent formula evaluation by common spreadsheets.
    text = "" if value is None else str(value)
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else text


def build_review_rows(labels, groups, docs, chunks, validation_report, expected):
    """Reconstruct fallback text from verified pinned chunks, not from a model.

    A Step 19 decision records chunk identity, not answer text. Reconstruction
    is exact under the deterministic fallback contract. Annotations remain
    offline evidence, never model inputs.
    """
    truth = index_truth(labels)
    if not truth or any(v is None for v in truth.values()):
        raise ValueError("Complete annotations required")
    if (validation_report.get("status") != "pipeline_validation_passed"
            or validation_report.get("split") != "validation"
            or validation_report.get("n_technical_errors") != 0
            or validation_report.get("n_replay_mismatches") != 0
            or validation_report.get("n_annotations") != len(labels)
            or not validation_report.get("gates")
            or not all(v is True for v in validation_report["gates"].values())):
        raise ValueError("Successful matching Step 19 run required")
    doc_map = {pair(d): d for d in docs}
    by_chunk = {c["chunk_id"]: c for c in chunks}
    if len(doc_map) != len(docs) or len(by_chunk) != len(chunks):
        raise ValueError("Duplicate source identity")
    decisions = {}
    for d in validation_report["decisions"]:
        key = join_key(d)
        if (key not in truth or key in decisions or d["status"] != "ok"
                or d["matches_replay"] is not True
                or d["expected_chunk_id"] != d["actual_chunk_id"]
                or key not in expected or expected[key] != d["actual_chunk_id"]):
            raise ValueError("Pipeline decision differs from frozen replay")
        decisions[key] = d
    if set(decisions) != set(truth) or set(expected) != set(truth):
        raise ValueError("Incomplete pipeline decisions")
    rows, answered_groups = [], set()
    counts = Counter()
    for label in labels:
        key = join_key(label)
        answerable, gold = truth[key]
        d = decisions[key]
        cid = d["actual_chunk_id"]
        when = _utc(label["timestamp"])
        source = by_chunk[cid] if cid is not None else None
        if source is not None:
            official = doc_map.get(pair(source))
            if (official is None or not _active(official, when)
                    or source["text"] not in official["content"]):
                raise ValueError("Cited source is not verified against the official snapshot")
        for ref in gold:
            if ref not in doc_map or not _active(doc_map[ref], when):
                raise ValueError("Expected source is missing or inactive")
        if source is not None:
            outcome = "relevant_source" if pair(source) in gold else "wrong_source"
            answered_groups.add(groups[key[0]])
        else:
            outcome = "unnecessary_abstention" if answerable else "appropriate_abstention"
        counts[outcome] += 1
        counts["wrong_unanswerable"] += int(source is not None and not answerable)
        answer = generate_fallback([source] if source is not None else [])["answer"]
        values = {
            "priority": "high" if outcome in ("wrong_source", "unnecessary_abstention") else "normal",
            "query_id": key[0], "official_corpus_version": key[1], "group_id": groups[key[0]],
            "query": label["query"], "annotation_answerable": "yes" if answerable else "no",
            "reference_answer": label.get("reference_answer"),
            "expected_documents": " | ".join(f"{doc_id} v{version}" for doc_id, version in sorted(gold)),
            "expected_source_text": "\n\n".join(
                f"{ref[0]} v{ref[1]}: {doc_map[ref]['content']}" for ref in sorted(gold)),
            "actual_chunk_id": cid,
            "actual_document": f"{source['document_id']} v{source['version']}" if source else None,
            "actual_answer": answer, "abstention_reason": d["abstention_reason"],
            "automatic_outcome": outcome,
        }
        rows.append({**{f: _cell(values[f]) for f in EVIDENCE_FIELDS},
                     **{f: "" for f in MANUAL_FIELDS}})
    emitted = counts["relevant_source"] + counts["wrong_source"]
    expected_metrics = {
        "n_emitted": emitted,
        "n_relevant_source_answers": counts["relevant_source"],
        "n_wrong_source_answers": counts["wrong_source"],
        "n_wrong_unanswerable_answers": counts["wrong_unanswerable"],
        "n_answered_groups": len(answered_groups),
        "wrong_source_rate": ratio(counts["wrong_source"], emitted),
        "correct_source_coverage": ratio(counts["relevant_source"], sum(v[0] for v in truth.values())),
    }
    if expected_metrics != validation_report["source_metrics"]:
        raise ValueError("Reconstructed metrics differ from validated pipeline")
    return sorted(rows, key=lambda r: (r["priority"] != "high",
                                      r["automatic_outcome"] != "wrong_source", r["query_id"]))


def summarize_review(evidence_rows, edited_rows):
    """Audit all editable verdicts; evidence columns must be unchanged.

    Human conclusions are diagnostic only. They never edit the golden data,
    claim whole-dataset approval or activate an experimental policy.
    """
    def key(r):
        return r["query_id"], r["official_corpus_version"]

    evidence = {key(r): r for r in evidence_rows}
    edited = {key(r): r for r in edited_rows}
    if (not evidence or len(evidence) != len(evidence_rows)
            or len(edited) != len(edited_rows) or set(evidence) != set(edited)):
        raise ValueError("Missing, duplicate or unexpected review row")
    annotations, answers, auto = Counter(), Counter(), Counter()
    pending = uncertain = complete = 0
    problems = []
    for k, original in evidence.items():
        row = edited[k]
        # Excel on Windows may change embedded LF to CRLF inside CSV cells.
        # Normalize only line endings, preserving all other evidence characters.
        def newline_normalized(value):
            return value.replace("\r\n", "\n").replace("\r", "\n")
        if set(row) != set(FIELDS) or any(
                newline_normalized(row[f]) != newline_normalized(original[f]) for f in EVIDENCE_FIELDS):
            raise ValueError(f"Evidence cells changed for {k[0]}")
        a, b, notes = (row[f].strip() for f in MANUAL_FIELDS)
        auto[original["automatic_outcome"]] += 1
        emitted = bool(original["actual_chunk_id"])
        valid_answers = {"correct", "partial", "incorrect", "uncertain"} if emitted else {
            "appropriate", "unnecessary", "uncertain"}
        if a and a not in {"valid", "invalid", "uncertain"}:
            raise ValueError(f"Invalid annotation verdict for {k[0]}")
        if b and b not in valid_answers:
            raise ValueError(f"Invalid answer verdict for {k[0]}")
        if not a or not b:
            pending += 1
            continue
        if (a != "valid" or b not in {"correct", "appropriate"}) and not notes:
            raise ValueError(f"Notes required for problematic verdict: {k[0]}")
        complete += 1
        annotations[a] += 1
        answers[b] += 1
        uncertain += int("uncertain" in (a, b))
        if a != "valid" or b not in {"correct", "appropriate"}:
            problems.append({"query_id": k[0], "official_corpus_version": k[1],
                             "annotation_verdict": a, "answer_verdict": b, "notes": notes})
    emitted = auto["relevant_source"] + auto["wrong_source"]
    reviewed_emitted = sum(answers[x] for x in ("correct", "partial", "incorrect"))
    # Count uncertain emitted separately from uncertain abstentions.
    reviewed_emitted += sum(
        bool(evidence[k]["actual_chunk_id"]) and bool(r["annotation_verdict"].strip())
        and r["answer_verdict"].strip() == "uncertain" for k, r in edited.items())
    if pending:
        status = "review_pending"
    elif uncertain or annotations["invalid"]:
        status = "annotation_or_answer_review_required"
    else:
        status = "human_review_completed"
    return {
        "schema_version": 1, "split": "validation", "status": status,
        "n_rows": len(evidence), "n_completed": complete, "n_pending": pending,
        "n_uncertain_rows": uncertain,
        "automatic_counts": dict(auto),
        "annotation_verdict_counts": dict(annotations), "answer_verdict_counts": dict(answers),
        "manual_full_correctness_rate_reviewed_emitted": ratio(answers["correct"], reviewed_emitted),
        "n_reviewed_emitted": reviewed_emitted, "n_emitted": emitted,
        "automatic_correct_abstention_rate": ratio(
            auto["appropriate_abstention"], auto["appropriate_abstention"] +
            sum(r["annotation_answerable"] == "no" and r["actual_chunk_id"] != ""
                for r in evidence_rows)),
        "findings": problems,
        "deployment_approved": False, "production_config_modified": False,
        "active_index_modified": False, "golden_dataset_modified": False,
        "human_review_scope": "only the selected official snapshot and validation annotations",
    }
