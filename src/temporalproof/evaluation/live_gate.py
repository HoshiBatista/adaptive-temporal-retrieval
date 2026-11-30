"""GPU retrieval and fixed-gate evaluation under the immutable M4.25 protocol."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, normalize, verify_split
from temporalproof.evaluation.baseline import _write_json, evaluate_query, source_snapshot
from temporalproof.evaluation.candidate_depth import cache_index
from temporalproof.evaluation.date_gate import summarize
from temporalproof.evaluation.frozen_validation import verify_fit_ids
from temporalproof.evaluation.gated_validation import gated_rank, rank_temporal
from temporalproof.evaluation.pair_logistic import grams
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.evaluation.qet_ablation import ALL_METRICS
from temporalproof.evaluation.rank_blend import verify_source
from temporalproof.retrieval.bm25 import BM25Retriever
from temporalproof.retrieval.document_time import analyze_document_time
from temporalproof.retrieval.encoder import DEFAULT_MODEL, E5Encoder
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.routing.cross_validation import grouped_interval
from temporalproof.routing.targets import training_groups

PROTOCOL = Path("experiments/configs/m4_fixed_gate_final_v1.json")
PROTOCOL_SHA = "758f3fe4cdd58639b1b5d411df360b039ee0569bac11f0abeabe2876e1ff156b"
PREVIOUS_SHA = "2a1ec0cc06fecab849df6a737cbc343134864e7f947a85fe871341a5652de6af"


def load_protocol(path: Path) -> dict:
    if sha256_file(path) != PROTOCOL_SHA:
        raise ValueError("frozen comparison protocol differs")
    protocol = json.loads(path.read_text())
    package = Path(__file__).parents[1]
    for name, digest in protocol["source_modules_sha256"].items():
        if sha256_file(package / name) != digest:
            raise ValueError("frozen ranking implementation differs")
    return protocol


def smoke_ids(ids, groups, count=100):
    if len(ids) != len(set(ids)) or not set(ids) <= groups.keys():
        raise ValueError("invalid training selection")
    unique = sorted(
        set(groups[q] for q in ids),
        key=lambda g: (hashlib.sha256(("M4.25:" + g).encode()).hexdigest(), g),
    )
    if count < 1 or count > len(unique):
        raise ValueError("invalid group count")
    chosen = set(unique[:count])
    return sorted(q for q in ids if groups[q] in chosen)


def evaluation_selection(split, fit_ids, confirmation_ids, final_test=False, expected_count=447):
    if not set(fit_ids) <= set(split.query_ids("train")):
        raise ValueError("fitting IDs must belong to train")
    groups = {
        q: hashlib.sha256(json.dumps(sorted(group)).encode()).hexdigest()
        for partition in ("train", "validation", "test")
        for group in split.groups[partition]
        for q in group
    }
    if final_test:
        ids = split.query_ids("test")
        if len(ids) != expected_count:
            raise ValueError("final test must include every frozen query")
    else:
        ids = smoke_ids(confirmation_ids, training_groups(split))
    if {groups[q] for q in ids} & {groups[q] for q in fit_ids}:
        raise ValueError("evaluation/fitting group overlap")
    return ids, groups


def quality_summary(rows, groups):
    result = summarize(rows, groups)
    result["method_means"] = {
        mode: {metric: float(np.mean([r[mode][metric] for r in rows])) for metric in ALL_METRICS}
        for mode in ("baseline", "always", "gated")
    }
    result["metrics"]["always_vs_baseline"] = {}
    for metric in ALL_METRICS:
        a = result["method_means"]["baseline"][metric]
        b = result["method_means"]["always"][metric]
        delta = [r["always"][metric] - r["baseline"][metric] for r in rows]
        result["metrics"]["always_vs_baseline"][metric] = {
            "control": a,
            "candidate": b,
            "delta": float(np.mean(delta)),
            "paired_group_95_interval": grouped_interval(
                delta, [groups[r["query_id"]] for r in rows], 1729, 2000
            ),
        }
    return result


def method_order(position):
    modes = ("hybrid", "always", "gated")
    offset = position % len(modes)
    return modes[offset:] + modes[:offset]


def timing_summary(values):
    return {
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.median(values)),
        "p95_ms": float(np.quantile(values, 0.95)),
        "sequential_queries_per_second": float(1000 / np.mean(values)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--final-test", action="store_true", help="evaluate all frozen test queries"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise ValueError("set single-thread benchmark environment")
    protocol = load_protocol(PROTOCOL)
    source_root = Path("artifacts/m4/company_policies_train500_v1")
    verify_source(source_root, protocol["candidate_source_sha256"])
    if (
        sha256_file(source_root / "config.json") != protocol["source_config_sha256"]
        or sha256_file(DEFAULT_SPLIT) != protocol["split_sha256"]
    ):
        raise ValueError("retrieval configuration or split differs")
    model_root = Path("artifacts/m4/confirmation_train_remaining_v1")
    for filename, key in (("frozen_models.json", "model_sha256"), ("plan.json", "fit_plan_sha256")):
        if sha256_file(model_root / filename) != protocol[key]:
            raise ValueError("frozen model/fitting plan differs")
    fit_plan = json.loads((model_root / "plan.json").read_text())
    if fit_plan["fit_query_ids"] != protocol["fit_query_ids"]:
        raise ValueError("fitting query IDs differ")
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    verify_split(split, records, protocol["archive_sha256"])
    verify_fit_ids(split, protocol["fit_query_ids"])
    ids, groups = evaluation_selection(
        split,
        protocol["fit_query_ids"],
        fit_plan["confirmation_query_ids"],
        final_test=args.final_test,
        expected_count=protocol["final_test"]["expected_queries"],
    )
    args.output.mkdir(parents=True)
    plan = {
        "stage": "M4.26" if args.final_test else "M4.25",
        "protocol_sha256": PROTOCOL_SHA,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "selected_query_ids": ids,
        "partition": "test" if args.final_test else "remaining_train_smoke",
        "group_count": len({groups[q] for q in ids}),
        "refit": False,
        "validation_evaluated": False,
        "test_evaluated": args.final_test,
        "fitting_groups_disjoint": True,
        "provenance": (
            "first final-test evaluation of a validation-motivated fixed gate"
            if args.final_test
            else "known-outcome train smoke; no independent quality confirmation"
        ),
    }
    _write_json(args.output / "plan.json", plan)
    by_query = {r.index: r for r in records}
    documents = [d for r in records for d in r.docs_ko]
    if len(documents) != protocol["retrieval"]["corpus_documents"]:
        raise ValueError("corpus size differs")
    build = {}
    start = perf_counter()
    words = {d.global_doc_id: set(normalize(d.text).split()) for d in documents}
    trigrams = {d.global_doc_id: grams(d.text) for d in documents}
    dates = {d.global_doc_id: analyze_document_time(d.text).start for d in documents}
    build["feature_date_cache_ms"] = (perf_counter() - start) * 1000
    start = perf_counter()
    bm = protocol["retrieval"]["bm25"]
    sparse = BM25Retriever(documents, k1=bm["k1"], b=bm["b"], epsilon=bm["epsilon"])
    build["bm25_build_ms"] = (perf_counter() - start) * 1000
    start = perf_counter()
    dense = cache_index(
        Path("artifacts/embeddings/e5_small"), protocol["retrieval"]["embedding_cache"], documents
    )
    build["verified_cache_load_and_dense_index_ms"] = (perf_counter() - start) * 1000
    enc = protocol["retrieval"]["encoder"]
    start = perf_counter()
    encoder = E5Encoder(
        DEFAULT_MODEL, batch_size=enc["encoder_batch_size"], max_length=enc["encoder_max_length"]
    )
    build["encoder_startup_ms"] = (perf_counter() - start) * 1000
    state = json.loads((model_root / "frozen_models.json").read_text())["temporal"]

    def ranker(query, hits):
        return rank_temporal(query, hits, words, trigrams, dates, state)

    def execute(mode, query):
        start = perf_counter()
        semantic = dense.search(encoder.encode([query], kind="query")[0], 100)
        hits = reciprocal_rank_fusion([sparse.search(query, 100), semantic], 100, 60)
        retrieved = perf_counter()
        route = mode == "always"
        if mode == "always":
            ranked = ranker(query, hits)
        elif mode == "gated":
            route, ranked = gated_rank(query, hits, dates, ranker)
        else:
            ranked = hits
        stop = perf_counter()
        return (
            hits,
            ranked,
            route,
            {
                "retrieval_ms": (retrieved - start) * 1000,
                "postprocessing_ms": (stop - retrieved) * 1000,
                "total_ms": (stop - start) * 1000,
            },
        )

    for q in ids[:3]:
        for mode in protocol["methods"]:
            execute(mode, by_query[q].query_ko)
    predictions, timings = [], []
    for position, q in enumerate(ids):
        row = {"query_id": q}
        original = None
        for mode in method_order(position):
            hits, ranked, route, timing = execute(mode, by_query[q].query_ko)
            if original is None:
                original = hits
            if hits != original:
                raise ValueError("independent retrieval parity failed")
            row[mode + "_ids"] = [h.doc_id for h in ranked]
            if mode == "gated":
                row["route"] = route
            timings.append({"query_id": q, "mode": mode, **timing})
        if any(set(row[mode + "_ids"]) != set(row["hybrid_ids"]) for mode in ("always", "gated")):
            raise ValueError("candidate pool changed")
        predictions.append(row)
        if (position + 1) % 100 == 0:
            print(f"Collected {position + 1}/{len(ids)}", flush=True)
    write_rows(args.output / "predictions.jsonl", predictions)
    write_rows(args.output / "timings.jsonl", timings)
    # No test outcomes are accessed until all test predictions have been saved.
    previous = None
    if not args.final_test:
        previous_path = model_root / "predictions.jsonl"
        if sha256_file(previous_path) != PREVIOUS_SHA:
            raise ValueError("M4.20 predictions changed")
        previous = {r["query_id"]: r for r in read_rows(previous_path)}
    from temporalproof.retrieval.bm25 import Hit

    rows = []
    for row in predictions:
        q = row["query_id"]
        if previous is not None and (
            row["hybrid_ids"] != previous[q]["baseline_ids"]
            or row["always_ids"] != previous[q]["temporal_ids"]
        ):
            raise ValueError("M4.20 rank parity failed")
        scores = {"query_id": q, "route": row["route"]}
        for mode, name in (("hybrid", "baseline"), ("always", "always"), ("gated", "gated")):
            scores[name] = evaluate_query(
                by_query[q], [Hit(d, 1 / rank) for rank, d in enumerate(row[mode + "_ids"], 1)]
            )
        if any(
            scores[m]["recall_at_100"] != scores["baseline"]["recall_at_100"]
            for m in ("always", "gated")
        ):
            raise ValueError("candidate recall changed")
        if not row["route"] and row["gated_ids"] != row["hybrid_ids"]:
            raise ValueError("bypass ranking changed")
        rows.append(scores)
    write_rows(args.output / "per_query.jsonl", rows)
    _write_json(args.output / "summary.json", {"plan": plan, **quality_summary(rows, groups)})
    _write_json(
        args.output / "timing.json",
        {
            "protocol": protocol["timing"],
            "build": build,
            "methods": {
                mode: {
                    key: timing_summary([r[key] for r in timings if r["mode"] == mode])
                    for key in ("retrieval_ms", "postprocessing_ms", "total_ms")
                }
                for mode in protocol["methods"]
            },
            "encoder_profile": encoder.profile(),
        },
    )
    print(json.dumps({"queries": len(ids), "routes": sum(r["route"] for r in rows)}))


if __name__ == "__main__":
    main()
