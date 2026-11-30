"""Retrospective English-cue coverage on Iota with Law reserved and unopened."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from temporalproof.data.source import sha256_file
from temporalproof.data.tempo import load_iota
from temporalproof.evaluation.baseline import _write_json, source_snapshot
from temporalproof.evaluation.live_gate import PROTOCOL, load_protocol
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.retrieval.english_time_cues import RULE_VERSION, english_time_cues

CONFIG = Path("experiments/configs/m4_english_time_audit_v1.json")
CONFIG_SHA = "6441e160bd35e94349ced3d62311b830525dc2acbceed083c2448b93a715cb69"


def coverage(rows):
    result = {"records": len(rows)}
    fields = (
        "explicit_day_count",
        "yearless_day_count",
        "standalone_year_count",
        "ambiguous_numeric_count",
        "invalid_calendar_count",
        "policy_context_day_count",
    )
    for name in fields:
        result[name + "_records"] = sum(row[name] > 0 for row in rows)
        result[name + "_mentions"] = sum(row[name] for row in rows)
    result["any_cue_records"] = sum(row["has_temporal_cue"] for row in rows)
    result["cue_family_records"] = dict(Counter(f for row in rows for f in row["cue_families"]))
    return result


def feature_row(identifier, text):
    cues = english_time_cues(text)
    return {
        "id": identifier,
        "raw_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        **asdict(cues),
        "has_temporal_cue": cues.has_temporal_cue,
        "has_calendar_mention": cues.has_calendar_mention,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    if sha256_file(CONFIG) != CONFIG_SHA:
        raise ValueError("English diagnostic plan changed")
    config = json.loads(CONFIG.read_text())
    if config["rule_version"] != RULE_VERSION:
        raise ValueError("feature version mismatch")
    source = Path("experiments/results/m4_tempo_iota_transfer_v1.json")
    if sha256_file(source) != config["development_source_aggregate_sha256"]:
        raise ValueError("Iota source provenance changed")
    candidate_path = Path("artifacts/m4/tempo_iota_transfer_v1/predictions.jsonl")
    if sha256_file(candidate_path) != config["development_candidate_predictions_sha256"]:
        raise ValueError("hybrid candidate evidence changed")
    load_protocol(PROTOCOL)  # Frozen Korean controls are not modified by this diagnostic.
    docs, examples, steps = load_iota()
    args.output.mkdir(parents=True)
    plan = {
        "stage": "M4.28",
        "config": config,
        "config_sha256": CONFIG_SHA,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "feature_module_sha256": sha256_file(
            Path(__file__).parents[1] / "retrieval/english_time_cues.py"
        ),
        "selected_query_ids": [e.id for e in examples],
        "guidance_is_inference_input": False,
        "ranking_scored": False,
        "reserved_domain_opened": False,
        "new_model_fit": False,
    }
    _write_json(args.output / "plan.json", plan)
    documents = sorted(docs, key=lambda d: d.id)
    doc_rows = [feature_row(doc.id, doc.content) for doc in documents]
    query_rows = [feature_row(example.id, example.query) for example in examples]
    candidates = read_rows(candidate_path)
    if [r["query_id"] for r in candidates] != [e.id for e in examples]:
        raise ValueError("query selection changed")
    for row, candidate in zip(query_rows, candidates, strict=True):
        selected = [doc_rows[i] for i in candidate["hybrid_ids"]]
        row["top100_explicit_day_documents"] = sum(r["explicit_day_count"] > 0 for r in selected)
        row["top100_policy_context_documents"] = sum(
            r["policy_context_day_count"] > 0 for r in selected
        )
    write_rows(args.output / "document_features.jsonl", doc_rows)
    write_rows(args.output / "query_features.jsonl", query_rows)
    # Published annotations enter only after every text-only feature is saved.
    annotations = {s["id"]: s["query_guidance"] for s in steps}
    if set(annotations) != {e.id for e in examples}:
        raise ValueError("published annotation query IDs differ")
    by_intent = {}
    for intent in sorted({a["temporal_intent"] for a in annotations.values()}):
        selected = [r for r in query_rows if annotations[r["id"]]["temporal_intent"] == intent]
        by_intent[intent] = coverage(selected)
    result = {
        "plan": plan,
        "queries": coverage(query_rows),
        "documents": coverage(doc_rows),
        "queries_with_top100_explicit_day_document": sum(
            r["top100_explicit_day_documents"] > 0 for r in query_rows
        ),
        "queries_with_top100_policy_context_document": sum(
            r["top100_policy_context_documents"] > 0 for r in query_rows
        ),
        "published_intent_counts": dict(
            Counter(a["temporal_intent"] for a in annotations.values())
        ),
        "published_granularity_counts": dict(
            Counter(a["expected_granularity"] for a in annotations.values())
        ),
        "published_is_temporal_counts": dict(
            Counter(str(a["is_temporal_query"]) for a in annotations.values())
        ),
        "feature_coverage_by_published_intent": by_intent,
        "target_time_selected": False,
        "document_validity_inferred": False,
        "annotation_accuracy_estimated": False,
        "reserved_domain": config["reserved_domain"],
    }
    _write_json(args.output / "summary.json", result)
    print(json.dumps({"queries": result["queries"], "documents": result["documents"]}))


if __name__ == "__main__":
    main()
