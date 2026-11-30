"""Development transfer and CPU timing of the frozen M4.22 explicit-date gate."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import (
    DEFAULT_SPLIT,
    SplitManifest,
    normalize,
    select_queries,
    verify_split,
)
from temporalproof.evaluation.baseline import _write_json, evaluate_query, source_snapshot
from temporalproof.evaluation.date_gate import policy_date_gate, summarize
from temporalproof.evaluation.exact_start import query_day
from temporalproof.evaluation.pair_logistic import grams, pair_features, temporal_pair_features
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.evaluation.qet_ablation import ALL_METRICS
from temporalproof.evaluation.rank_blend import load_trec, verify_source
from temporalproof.evaluation.router_validation import validation_groups
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.document_time import analyze_document_time
from temporalproof.retrieval.frozen_pair import frozen_pair_scores
from temporalproof.retrieval.query_time import analyze_query_time

MODEL_SHA = "3558945aaf7b70019779187b93ed4ca8c85ad07d34468f2256c60e10a0511110"
FIT_PLAN_SHA = "ff5f328c234ded9690bfc70cedae8a2ea0bb0f13c5633321079383982b0b1915"
VALIDATION_SHA = "9d89e4079b6744f87001023c12df13073dd08550a9ace13037d34e84bb463892"


def verify_fit_ids(split, fit_ids):
    if fit_ids != select_queries(split, "train", 500, 1729):
        raise ValueError("model fitting IDs differ from original train500")


def gated_rank(query, hits, dates, ranker):
    """Bypass feature construction and scoring when the fixed gate is closed."""
    route = policy_date_gate(query, [dates[h.doc_id] for h in hits])
    return route, ranker(query, hits) if route else hits


def rank_temporal(query, hits, words, trigrams, dates, state):
    qw, qg = set(normalize(query).split()), grams(query)
    target = query_day(analyze_query_time(query))
    matrix = np.array(
        [
            pair_features(qw, qg, words[h.doc_id], trigrams[h.doc_id], rank, h.score)
            + temporal_pair_features(target, dates[h.doc_id])
            for rank, h in enumerate(hits, 1)
        ]
    )
    scores = frozen_pair_scores(matrix, state)
    order = sorted(zip(hits, scores, strict=True), key=lambda v: (-v[1], v[0].doc_id))
    return [Hit(h.doc_id, float(score)) for h, score in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    model_root = Path("artifacts/m4/confirmation_train_remaining_v1")
    source_root = Path("artifacts/m4/router_validation495_v2")
    if (
        sha256_file(model_root / "frozen_models.json") != MODEL_SHA
        or sha256_file(model_root / "plan.json") != FIT_PLAN_SHA
    ):
        raise ValueError("frozen model or fitting protocol mismatch")
    states = json.loads((model_root / "frozen_models.json").read_text())
    fit_plan = json.loads((model_root / "plan.json").read_text())
    source = verify_source(source_root, VALIDATION_SHA)
    if source["archive_sha256"] != ARCHIVE_SHA256 or source["split_sha256"] != sha256_file(
        DEFAULT_SPLIT
    ):
        raise ValueError("source data differs")
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    verify_split(split, records, ARCHIVE_SHA256)
    verify_fit_ids(split, fit_plan["fit_query_ids"])
    ids = select_queries(split, "validation", len(split.query_ids("validation")), 1729)
    source_plan = json.loads((source_root / "plan.json").read_text())
    if (
        len(ids) != 495
        or source_plan["selected_query_ids"] != ids
        or source_plan["test_partition_evaluated"]
    ):
        raise ValueError("validation selection differs")
    audit = Path("experiments/results/m4_document_time_audit_train_v1.json")
    if sha256_file(audit) != "7459449e924a2f7c1ef16a703d8bd320f07cd5a41f3dfd6478db40930e51e271":
        raise ValueError("date audit differs")
    frozen = json.loads(audit.read_text())["frozen_extractor"]
    retrieval = Path(__file__).parents[1] / "retrieval"
    if (
        sha256_file(retrieval / "query_time.py") != frozen["date_parser_sha256"]
        or sha256_file(retrieval / "document_time.py") != frozen["module_sha256"]
    ):
        raise ValueError("date parser changed")
    fast = load_trec(source_root / "fast/run.trec", ids, 100)
    by_query = {r.index: r for r in records}
    texts = {d.global_doc_id: d.text for r in records for d in r.docs_ko}
    cache_start = perf_counter()
    words = {d: set(normalize(text).split()) for d, text in texts.items()}
    trigrams = {d: grams(text) for d, text in texts.items()}
    start = perf_counter()
    dates = {d: analyze_document_time(text).start for d, text in texts.items()}
    date_build_ms = (perf_counter() - start) * 1000
    cache_build_ms = (perf_counter() - cache_start) * 1000
    args.output.mkdir(parents=True)
    previous_root = Path("artifacts/m4/pair_frozen_validation495_v1")
    previous_sha = "bd1165e4a23f4dc3fd375311993305120ff19ec8e87936eb93d28c74f726bf91"
    if sha256_file(previous_root / "predictions.jsonl") != previous_sha:
        raise ValueError("M4.21 predictions changed")
    plan = {
        "stage": "M4.23",
        "partition": "development_validation",
        "model_sha256": MODEL_SHA,
        "fit_plan_sha256": FIT_PLAN_SHA,
        "validation_source_sha256": VALIDATION_SHA,
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": sha256_file(DEFAULT_SPLIT),
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "selected_query_ids": ids,
        "document_count": len(texts),
        "gate": "M4.22 explicit policy query day AND any known candidate rule-start date",
        "gate_module_sha256": sha256_file(Path(__file__).with_name("date_gate.py")),
        "prior_predictions_sha256": previous_sha,
        "provenance": "validation-motivated rule; development transfer only",
        "primary": "gated versus hybrid full-qrel nDCG10",
        "document_scope": "full shared unlabeled corpus",
        "seed": 1729,
        "bootstrap_samples": 2000,
        "refit": False,
        "test_evaluated": False,
    }
    _write_json(args.output / "plan.json", plan)

    def ranker(query, hits):
        return rank_temporal(query, hits, words, trigrams, dates, states["temporal"])

    # Warm both callbacks without accessing query judgments.
    for _ in range(3):
        ranker(by_query[ids[0]].query_ko, fast[ids[0]])
        gated_rank(by_query[ids[0]].query_ko, fast[ids[0]], dates, ranker)
    predictions = []
    timings = {"always": [], "gated": []}
    for number, q in enumerate(ids):
        query = by_query[q].query_ko
        ranked = {}
        # Alternate callback order to reduce systematic warm-cache advantage.
        order = ("always", "gated") if number % 2 == 0 else ("gated", "always")
        for mode in order:
            start = perf_counter()
            if mode == "gated":
                route, ranked[mode] = gated_rank(query, fast[q], dates, ranker)
            else:
                ranked[mode] = ranker(query, fast[q])
            timings[mode].append((perf_counter() - start) * 1000)
        row = {"query_id": q, "route": route, "baseline_ids": [h.doc_id for h in fast[q]]}
        for mode in ("always", "gated"):
            row[mode + "_ids"] = [h.doc_id for h in ranked[mode]]
            if set(row[mode + "_ids"]) != set(row["baseline_ids"]):
                raise ValueError("candidate pool changed")
        predictions.append(row)
    write_rows(args.output / "predictions.jsonl", predictions)
    # Outcomes and previous ranks are opened only after current inference is saved.
    previous = {r["query_id"]: r for r in read_rows(previous_root / "predictions.jsonl")}
    if any(r["always_ids"] != previous[r["query_id"]]["temporal_ids"] for r in predictions):
        raise ValueError("frozen scorer parity failed")
    qrels = "".join(
        f"{q}\t0\t{d}\t1\n" for q in ids for d in sorted(by_query[q].gold_docs_final_global)
    )
    if qrels.encode() != (source_root / "fast/qrels.tsv").read_bytes():
        raise ValueError("published qrels differ")
    old_metrics = {r["query_id"]: r for r in read_rows(source_root / "fast/per_query.jsonl")}
    rows = []
    for row in predictions:
        q = row["query_id"]
        scores = {"query_id": q, "route": row["route"]}
        for mode in ("baseline", "always", "gated"):
            scores[mode] = evaluate_query(
                by_query[q], [Hit(d, 1 / rank) for rank, d in enumerate(row[mode + "_ids"], 1)]
            )
        if any(scores["baseline"][m] != old_metrics[q][m] for m in ALL_METRICS):
            raise ValueError("baseline metric parity failed")
        if any(
            scores[m]["recall_at_100"] != scores["baseline"]["recall_at_100"]
            for m in ("always", "gated")
        ):
            raise ValueError("candidate recall changed")
        rows.append(scores)
    write_rows(args.output / "per_query.jsonl", rows)
    result = {"plan": plan, **summarize(rows, validation_groups(split))}
    _write_json(args.output / "summary.json", result)
    timing = {
        "scope": (
            "CPU callback including query parsing, gate, features and one scorer; "
            "excludes retrieval, I/O and cache build"
        ),
        "cache_build_ms": cache_build_ms,
        "date_cache_build_ms": date_build_ms,
        "concurrency": 1,
        "warmups": 3,
        "callback_order": "alternating",
        "methods": {
            mode: {
                "mean_ms": float(np.mean(values)),
                "p50_ms": float(np.median(values)),
                "p95_ms": float(np.quantile(values, 0.95)),
                "queries_per_second": float(1000 / np.mean(values)),
            }
            for mode, values in timings.items()
        },
    }
    _write_json(args.output / "timing.json", timing)
    print(json.dumps({"summary": result, "timing": timing}))


if __name__ == "__main__":
    main()
