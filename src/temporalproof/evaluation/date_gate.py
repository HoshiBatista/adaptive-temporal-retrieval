"""Retrospective training evaluation of a fixed explicit-policy-day gate."""

import argparse
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, select_queries, verify_split
from temporalproof.evaluation.baseline import _write_json, source_snapshot
from temporalproof.evaluation.candidate_depth import SOURCE_SHA
from temporalproof.evaluation.exact_start import query_day
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.evaluation.qet_ablation import ALL_METRICS
from temporalproof.evaluation.rank_blend import load_trec, verify_source
from temporalproof.retrieval.document_time import analyze_document_time
from temporalproof.retrieval.query_time import analyze_query_time
from temporalproof.routing.cross_validation import grouped_interval
from temporalproof.routing.targets import training_groups

PINS = {
    "pair_corpus_train500_v1/per_query.jsonl": (
        "7c4c333f25669f2f64d6e0d01443eff782c687d798d4e7b41990d09934424612"
    ),
    "confirmation_train_remaining_v1/per_query.jsonl": (
        "d998b96691b26b6c19bff032f39f0e77adffc15d89031928d17ffd85605e3aab"
    ),
    "confirmation_train_remaining_v1/predictions.jsonl": (
        "2a1ec0cc06fecab849df6a737cbc343134864e7f947a85fe871341a5652de6af"
    ),
    "confirmation_train_remaining_v1/plan.json": (
        "ff5f328c234ded9690bfc70cedae8a2ea0bb0f13c5633321079383982b0b1915"
    ),
}


def policy_date_gate(query: str, starts: Sequence[datetime | None]) -> bool:
    return query_day(analyze_query_time(query)) is not None and any(s is not None for s in starts)


def summarize(rows, groups):
    result = {"query_count": len(rows), "metrics": {}}
    for candidate, control in (("gated", "baseline"), ("gated", "always")):
        key = candidate + "_vs_" + control
        result["metrics"][key] = {}
        for metric in ALL_METRICS:
            a = np.array([r[control][metric] for r in rows])
            b = np.array([r[candidate][metric] for r in rows])
            delta = b - a
            result["metrics"][key][metric] = {
                "control": float(a.mean()),
                "candidate": float(b.mean()),
                "delta": float(delta.mean()),
                "paired_group_95_interval": grouped_interval(
                    delta, [groups[r["query_id"]] for r in rows], 1729, 2000
                ),
            }
    delta = [r["gated"]["ndcg_at_10"] - r["baseline"]["ndcg_at_10"] for r in rows]
    result["gains_regressions_unchanged"] = [
        sum(v > 1e-12 for v in delta),
        sum(v < -1e-12 for v in delta),
        sum(abs(v) <= 1e-12 for v in delta),
    ]
    result["routed_queries"] = sum(r["route"] for r in rows)
    result["route_fraction"] = result["routed_queries"] / len(rows)
    result["positive_hybrid_interval"] = (
        result["metrics"]["gated_vs_baseline"]["ndcg_at_10"]["paired_group_95_interval"][0] > 0
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    root = Path("artifacts/m4")
    for name, digest in PINS.items():
        if sha256_file(root / name) != digest:
            raise ValueError("source evidence mismatch")
    source = verify_source(root / "company_policies_train500_v1", SOURCE_SHA)
    if source["archive_sha256"] != ARCHIVE_SHA256 or source["split_sha256"] != sha256_file(
        DEFAULT_SPLIT
    ):
        raise ValueError("data mismatch")
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    verify_split(split, records, ARCHIVE_SHA256)
    ids = select_queries(split, "train", 500, 1729)
    remaining_plan = json.loads((root / "confirmation_train_remaining_v1/plan.json").read_text())
    remaining = remaining_plan["confirmation_query_ids"]
    groups = training_groups(split)
    if not set(remaining) <= set(split.query_ids("train")) or set(ids) & set(remaining):
        raise ValueError("query scope mismatch")
    if {groups[q] for q in ids} & {groups[q] for q in remaining}:
        raise ValueError("group overlap")
    audit = Path("experiments/results/m4_document_time_audit_train_v1.json")
    if sha256_file(audit) != "7459449e924a2f7c1ef16a703d8bd320f07cd5a41f3dfd6478db40930e51e271":
        raise ValueError("date audit mismatch")
    frozen = json.loads(audit.read_text())["frozen_extractor"]
    retrieval = Path(__file__).parents[1] / "retrieval"
    for name, digest in (
        ("query_time.py", frozen["date_parser_sha256"]),
        ("document_time.py", frozen["module_sha256"]),
    ):
        if sha256_file(retrieval / name) != digest:
            raise ValueError("date parser differs")
    args.output.mkdir(parents=True)
    plan = {
        "stage": "M4.22",
        "rule": "explicit policy-day query and at least one candidate with explicit start",
        "source_pins": PINS,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "split_sha256": sha256_file(DEFAULT_SPLIT),
        "partition": "train",
        "motivation": "M4.21 validation failures; retrospective training analysis",
        "document_scope": "full shared unlabeled corpus",
        "new_fit": False,
        "validation_scored": False,
        "test_scored": False,
    }
    _write_json(args.output / "plan.json", plan)
    queries = {r.index: r.query_ko for r in records}
    starts = {
        d.global_doc_id: analyze_document_time(d.text).start for r in records for d in r.docs_ko
    }
    fast = load_trec(root / "company_policies_train500_v1/fast/run.trec", ids, 100)
    baseline_ids = {q: [h.doc_id for h in hits] for q, hits in fast.items()}
    predictions = read_rows(root / "confirmation_train_remaining_v1/predictions.jsonl")
    if [r["query_id"] for r in predictions] != remaining:
        raise ValueError("confirmation candidate selection differs")
    baseline_ids.update({r["query_id"]: r["baseline_ids"] for r in predictions})
    routes = {
        q: policy_date_gate(queries[q], [starts[d] for d in baseline_ids[q]])
        for q in [*ids, *remaining]
    }
    write_rows(
        args.output / "decisions.jsonl", [{"query_id": q, "route": v} for q, v in routes.items()]
    )
    result = {**plan, "cohorts": {}}
    all_rows = []
    for name, path, expected, model_field in (
        ("train500_oof", "pair_corpus_train500_v1", ids, "learned"),
        ("remaining_train_frozen", "confirmation_train_remaining_v1", remaining, "temporal"),
    ):
        source_rows = read_rows(root / path / "per_query.jsonl")
        if [r["query_id"] for r in source_rows] != expected:
            raise ValueError("source query selection differs")
        rows = []
        for row in source_rows:
            q = row["query_id"]
            before = row["baseline"]
            always = row[model_field]
            if before["recall_at_100"] != always["recall_at_100"]:
                raise ValueError("source pool coverage mismatch")
            rows.append(
                {
                    "query_id": q,
                    "route": routes[q],
                    "baseline": before,
                    "always": always,
                    "gated": always if routes[q] else before,
                }
            )
        write_rows(args.output / (name + "_per_query.jsonl"), rows)
        result["cohorts"][name] = summarize(rows, groups)
        all_rows.extend(rows)
    result["cohorts"]["combined_training_diagnostic"] = summarize(all_rows, groups)
    _write_json(args.output / "summary.json", result)
    print(json.dumps(result["cohorts"], sort_keys=True))


if __name__ == "__main__":
    main()
