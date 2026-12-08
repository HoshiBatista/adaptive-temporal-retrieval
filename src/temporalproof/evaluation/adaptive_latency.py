"""NC4-L: post-fast feature extraction, frozen budget inference and live GPU execution."""

import argparse
import gc
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.budget_pilot import BUDGETS, prefix_fusion
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.dense_finetune import dense_rankings
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.nested_router import load_fold
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.evaluation.rerank_finetune import latency_summary
from temporalproof.evaluation.selective_latency import selective_fusion
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.portable_device import device_profile
from temporalproof.retrieval.reranker import MINILM
from temporalproof.routing.adaptive import feature_row, version_features
from temporalproof.routing.budget import choose_budget, predict_gains
from temporalproof.routing.features import extract_features
from temporalproof.training.nested_plan import NestedConfig, load_plan

PROTOCOL = Path("docs/nc4_adaptive_latency_protocol.md")
ARMS = ("fast0", "fixed25", "fixed50", "fixed100", "full25", "full50", "shuffled25", "shuffled50")


def live_features(record, state, documents):
    return feature_row(
        extract_features(
            record.query_ko,
            record.query_insert_time,
            state["sparse"][:100],
            state["dense"][:100],
            state["hybrid"][:100],
            documents,
        ),
        version_features(record.query_ko, [documents[d].text for d in state["fast"][:10]]),
    )


def execute(
    record,
    state,
    documents,
    ce,
    *,
    model=None,
    penalty=None,
    fixed_k=None,
    sync=lambda: None,
    clock=time.perf_counter,
):
    """One actual operation; neither labels nor expected decisions are accepted."""
    if (model is None) == (fixed_k is None):
        raise ValueError("exactly one policy or fixed budget required")
    if fixed_k is not None and fixed_k not in BUDGETS:
        raise ValueError("unsupported fixed budget")
    sync()
    started = clock()
    features = live_features(record, state, documents) if model is not None else None
    extracted = clock()
    k = (
        BUDGETS[int(choose_budget(predict_gains(model, [features]), penalty)[0])]
        if model is not None
        else fixed_k
    )
    routed = clock()
    fast = state["fast"]
    if k:
        logits, _ = ce.score(
            record.query_ko, [documents[d].text for d in fast[:k]], max_length=384, batch_size=64
        )
        values = logits.tolist()
        ranking = selective_fusion(fast, dict(zip(fast[:k], values, strict=True)), k)
    else:
        values, ranking = [], list(fast)
    sync()
    finished = clock()
    return {
        "k": k,
        "features": features,
        "logits": values,
        "ranking": ranking,
        "seconds": finished - started,
        "feature_seconds": extracted - started,
        "router_seconds": routed - extracted,
        "deep_seconds": finished - routed,
    }


def prepare(config, plan, cached, records, documents, torch, root, summary):
    from temporalproof.retrieval.portable_encoder import PortableE5

    r2 = json.loads(Path(config.r2b_config).read_text())
    prepared = Path(config.root) / "prepare"
    prep_summary = json.loads((prepared / "summary.json").read_text())
    committed = json.loads(
        Path("experiments/results/router_nested_cuda_v1/manifest.json").read_text()
    )
    if (
        sha256_file(prepared / "summary.json") != committed["upstream_summary_sha256"]["prepare"]
        or sha256_file(prepared / "lexical.jsonl") != prep_summary["lexical_sha256"]
    ):
        raise ValueError("original lexical cache changed")
    sparse = {
        r["query_id"]: [Hit(int(d), float(s)) for d, s in r["hits"]]
        for r in read_rows(prepared / "lexical.jsonl")
    }
    print("Preparing pinned E5 corpus/query vectors; excluded from request timers", flush=True)
    encoder = PortableE5(Path(config.root) / "outer/r2b_checkpoint", device="cuda", seed=1729)
    if encoder.weights_sha256 != summary["r2b_checkpoint_sha256"]:
        raise ValueError("E5 checkpoint changed")
    doc_ids = np.array(sorted(documents))
    corpus = encoder.encode(
        [documents[int(d)].text for d in doc_ids],
        kind="passage",
        max_length=r2["passage_inference_max_length"],
        batch_size=64,
    )
    vectors = encoder.encode(
        [records[q].query_ko for q in plan["outer_ids"]],
        kind="query",
        max_length=r2["query_max_length"],
        batch_size=64,
    )
    dense = dense_rankings(vectors, corpus, doc_ids, r2["candidate_depth"])
    del encoder, corpus, vectors
    gc.collect()
    torch.cuda.empty_cache()
    states, serialized = {}, []
    for q, hits in zip(plan["outer_ids"], dense, strict=True):
        fused = reciprocal_rank_fusion([sparse[q], hits], r2["candidate_depth"], r2["rrf_offset"])
        state = {
            "sparse": sparse[q],
            "dense": hits,
            "hybrid": fused,
            "fast": [h.doc_id for h in fused],
        }
        if state["fast"] != cached[q]["rankings"]["fast"]:
            raise ValueError("reconstructed fast pool differs; preserve attempt, no tuning")
        features = live_features(records[q], state, documents)
        for key, value in cached[q]["features"].items():
            if (
                (value is None) != (features[key] is None)
                or value is not None
                and abs(value - features[key]) > 1e-6
            ):
                raise ValueError("reconstructed feature drift exceeds frozen tolerance")
        states[q] = state
        serialized.append(
            {
                "query_id": q,
                "features": features,
                **{
                    name: [[h.doc_id, h.score] for h in state[name]]
                    for name in ("sparse", "dense", "hybrid")
                },
            }
        )
    write_rows(root / "fast_inputs.jsonl", serialized)
    return states


def analyze(traces, cached, records, plan, assignments):
    results, values, times = {}, {}, {}
    groups = [plan["group_of"][str(q)] for q in plan["outer_ids"]]
    for arm in ARMS:
        rows = [r for r in traces if r["arm"] == arm]
        expected_keys = {(s, q) for s in range(2) for q in plan["outer_ids"]}
        if (
            len(rows) != len(expected_keys)
            or {(r["sweep"], r["query_id"]) for r in rows} != expected_keys
        ):
            raise ValueError("incomplete/duplicate live arm coverage")
        metrics, exact, first, repeats, max_logit = [], 0, {}, 0, 0.0
        by_query, time_query = {}, {}
        for row in rows:
            q, k = row["query_id"], row["k"]
            if k != assignments[arm][str(q)]:
                raise ValueError("live choice differs from frozen assignment")
            components = [row[n] for n in ("feature_seconds", "router_seconds", "deep_seconds")]
            if (
                not np.isfinite(components + [row["seconds"]]).all()
                or min(components) < 0
                or row["seconds"] <= 0
                or abs(sum(components) - row["seconds"]) > 1e-10
            ):
                raise ValueError("invalid additive request timing")
            fast = cached[q]["rankings"]["fast"]
            logits = {d: cached[q]["ce_logits"][str(d)] for d in fast[:100]}
            ranking = row["ranking"]
            actual = (
                selective_fusion(fast, dict(zip(fast[:k], row["logits"], strict=True)), k)
                if k
                else fast
            )
            if ranking != actual:
                raise ValueError("trace rank/logit disagreement")
            exact += ranking == prefix_fusion(fast, logits, k)
            if k:
                max_logit = max(
                    max_logit,
                    max(abs(v - logits[d]) for d, v in zip(fast[:k], row["logits"], strict=True)),
                )
            gold = set(records[q].gold_docs_final_global)
            value = ndcg_at_k(ranking, gold, 10)
            metrics.append([value, recall_at_k(ranking, gold, 10), recall_at_k(ranking, gold, 100)])
            by_query.setdefault(q, []).append(value)
            time_query.setdefault(q, []).append(row["seconds"])
            if row["sweep"] == 0:
                first[q] = ranking
            else:
                repeats += ranking == first[q]
        values[arm] = np.array([np.mean(by_query[q]) for q in plan["outer_ids"]])
        times[arm] = np.array([np.mean(time_query[q]) for q in plan["outer_ids"]])
        pair_counts = [r["k"] for r in rows]
        results[arm] = {
            "requests": len(rows),
            "unique_queries": len(cached),
            "ndcg_at_10": float(np.mean(metrics, axis=0)[0]),
            "recall_at_10": float(np.mean(metrics, axis=0)[1]),
            "recall_at_100": float(np.mean(metrics, axis=0)[2]),
            "mean_ce_pairs": float(np.mean(pair_counts)),
            "skip_fraction": float(np.mean(np.array(pair_counts) == 0)),
            "k_histogram_per_sweep": {
                str(k): sum(v == k for v in assignments[arm].values()) for k in BUDGETS
            },
            "timing": {
                name: latency_summary([r[name] for r in rows])
                for name in ("seconds", "feature_seconds", "router_seconds", "deep_seconds")
            },
            "per_sweep_total": {
                str(s): latency_summary([r["seconds"] for r in rows if r["sweep"] == s])
                for s in range(2)
            },
            "sequential_operations_per_second": len(rows) / sum(r["seconds"] for r in rows),
            "exact_rank_matches_vs_cached": exact,
            "sweep2_exact_rank_matches_vs_sweep1": repeats,
            "max_abs_logit_difference_vs_cached": max_logit,
        }
    comparisons = {}
    for cap in (25, 50):
        candidate, control = f"full{cap}", f"shuffled{cap}"
        delta = values[candidate] - values[control]
        milliseconds = 1000 * (times[candidate] - times[control])
        comparisons[str(cap)] = {
            "ndcg_delta_full_minus_seeded_shuffle": float(delta.mean()),
            "descriptive_group_interval_975": grouped_interval_at(delta, groups, 1729, 2000, 0.975),
            "mean_ms_delta_full_minus_shuffle": float(milliseconds.mean()),
            "descriptive_group_ms_interval_95": grouped_interval_at(
                milliseconds, groups, 1729, 2000, 0.95
            ),
            "matched_pairs": results[candidate]["mean_ce_pairs"]
            == results[control]["mean_ce_pairs"],
            "matched_latency": False,
        }
    return {"arms": results, "paired_development_comparisons": comparisons}


def main():
    import torch

    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/nc4_adaptive_latency_v1"))
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/results/nc4_adaptive_latency_v1.json")
    )
    args = parser.parse_args()
    if args.root.exists() or args.output.exists() or not torch.cuda.is_available():
        parser.error("requires CUDA and new output paths")
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        parser.error("commit source/protocol before launch")
    config = NestedConfig.model_validate_json(
        Path("configs/experiments/router_nested_cuda_v1.json").read_text()
    )
    r3 = json.loads(Path(config.r3_config).read_text())
    if r3["pair_max_length"] != 384 or r3["inference_batch_size"] != 64:
        raise ValueError("N1 inference settings differ from frozen protocol")
    if torch.get_num_threads() != 1:
        raise ValueError("run with the CPU thread environment in the frozen protocol")
    plan = load_plan(config)
    _, summary = load_fold(config, plan, "outer")
    upstream = Path(config.root) / "outer"
    committed = json.loads(
        Path("experiments/results/router_nested_cuda_v1/manifest.json").read_text()
    )
    if (
        sha256_file(upstream / "summary.json") != committed["upstream_summary_sha256"]["outer"]
        or sha256_file(upstream / "predictions.jsonl") != summary["predictions_sha256"]
    ):
        raise ValueError("N1 outer inputs changed")
    fit_path = Path("artifacts/nc2_budget_v1/fit.json")
    nc2 = json.loads(Path("experiments/results/nc2_budget_v1.json").read_text())
    if sha256_file(fit_path) != nc2["fit_sha256"]:
        raise ValueError("frozen NC2 model/decisions changed")
    frozen = json.loads(fit_path.read_text())
    rows = read_rows(upstream / "predictions.jsonl")
    if [r["query_id"] for r in rows] != plan["outer_ids"]:
        raise ValueError("outer prediction partition mismatch")
    cached = {r["query_id"]: r for r in rows}
    model = frozen["models"]["full"]
    assignments = {}
    for arm in ARMS:
        if arm.startswith("full") or arm.startswith("shuffled"):
            cap = 25 if arm.endswith("25") else 50
            choice = np.array(frozen["choices"][f"full_{cap}"])
            expected = choose_budget(
                predict_gains(model, [r["features"] for r in rows]), model["penalties"][str(cap)]
            )
            if not np.array_equal(choice, expected):
                raise ValueError("NC2 decisions do not reproduce")
            if arm.startswith("shuffled"):
                choice = np.random.default_rng(1729).permutation(choice)
            ks = np.array(BUDGETS)[choice].tolist()
        else:
            ks = [0 if arm == "fast0" else int(arm[5:])] * len(rows)
        assignments[arm] = dict(zip(map(str, plan["outer_ids"]), ks, strict=True))
    protocol_hash = sha256_file(PROTOCOL)
    write_new(
        args.root / "manifest.json",
        {
            **source,
            "protocol_sha256": protocol_hash,
            "started_at": datetime.now(UTC).isoformat(),
            "nc2_fit_sha256": sha256_file(fit_path),
            "outer_summary_sha256": sha256_file(upstream / "summary.json"),
            "cpu_thread_environment": {
                n: os.environ.get(n)
                for n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            },
        },
    )
    write_new(args.root / "assignments.json", assignments)
    started = time.perf_counter()
    archive = load_archive_records(DEFAULT_ARCHIVE)
    records = {r.index: r for r in archive if r.index in cached}
    documents = {d.global_doc_id: d for r in archive for d in r.docs_ko}
    del archive
    states = prepare(config, plan, cached, records, documents, torch, args.root, summary)
    for q in plan["outer_ids"]:
        features = live_features(records[q], states[q], documents)
        for cap in (25, 50):
            k = BUDGETS[
                int(
                    choose_budget(predict_gains(model, [features]), model["penalties"][str(cap)])[0]
                )
            ]
            if k != assignments[f"full{cap}"][str(q)]:
                raise ValueError("reconstructed inputs change frozen decisions; abort")
    preparation_seconds = time.perf_counter() - started
    load_started = time.perf_counter()
    ce = PortableCrossEncoder(upstream / "r3_checkpoint", device="cuda", seed=1729)
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - load_started
    if ce.weights_sha256 != summary["r3_checkpoint_sha256"]:
        raise ValueError("R3 weights changed")

    def request(q, arm):
        kwargs = (
            {"model": model, "penalty": model["penalties"][arm[4:]]}
            if arm.startswith("full")
            else {"fixed_k": assignments[arm][str(q)]}
        )
        return execute(records[q], states[q], documents, ce, sync=torch.cuda.synchronize, **kwargs)

    warmup_started = time.perf_counter()
    for q in plan["outer_ids"][:3]:
        for arm in ARMS:
            request(q, arm)
    warmup_seconds = time.perf_counter() - warmup_started
    torch.cuda.reset_peak_memory_stats()
    count, started = 0, time.perf_counter()
    with (args.root / "requests.jsonl").open("x") as stream:
        for sweep in range(2):
            for position, q in enumerate(plan["outer_ids"]):
                shift = position % len(ARMS)
                order = ARMS[shift:] + ARMS[:shift]
                for arm in order if sweep == 0 else order[::-1]:
                    row = request(q, arm)
                    if row["k"] != assignments[arm][str(q)]:
                        raise ValueError("live budget drift after preparation")
                    stream.write(
                        json.dumps(
                            row | {"query_id": q, "arm": arm, "sweep": sweep}, allow_nan=False
                        )
                        + "\n"
                    )
                    stream.flush()
                    count += 1
                if (position + 1) % 40 == 0 or position + 1 == len(cached):
                    status = {
                        "sweep": sweep,
                        "queries_done": position + 1,
                        "requests": count,
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                    (args.root / "status.json").write_text(json.dumps(status) + "\n")
                    print(json.dumps(status), flush=True)
    if (
        source_snapshot(Path.cwd())["source_snapshot_sha256"] != source["source_snapshot_sha256"]
        or sha256_file(PROTOCOL) != protocol_hash
    ):
        raise ValueError("source/protocol drift during run")
    result = {
        "stage": "NC4_LIVE_FROZEN_BUDGET_INCREMENTAL_LATENCY",
        "scope": "historically observed N1 outer408 development; post-fast only",
        "source_commit": source["git_commit"],
        "source_snapshot_sha256": source["source_snapshot_sha256"],
        "protocol_sha256": protocol_hash,
        "nc2_fit_sha256": sha256_file(fit_path),
        "r3_checkpoint_sha256": ce.weights_sha256,
        "r2b_checkpoint_sha256": summary["r2b_checkpoint_sha256"],
        "tokenizer_model_id": MINILM.model_id,
        "tokenizer_revision": MINILM.revision,
        "plan_sha256": config.plan_sha256,
        "seed": 1729,
        "max_length": 384,
        "batch_size": 64,
        "alpha": 0.25,
        "resident_models_during_measurement": "R3 only; E5 released after preparation",
        "outer_summary_sha256": sha256_file(upstream / "summary.json"),
        "artifact_sha256": {
            name: sha256_file(args.root / name)
            for name in ("manifest.json", "assignments.json", "fast_inputs.jsonl", "requests.jsonl")
        },
        "preparation_seconds": preparation_seconds,
        "model_load_seconds": model_load_seconds,
        "warmup_seconds": warmup_seconds,
        "hardware": device_profile(torch, "cuda"),
        "finished_at": datetime.now(UTC).isoformat(),
        "concurrency": 1,
        "feature_extraction_live": True,
        "fast_retrieval_timed": False,
        "validation_test_transfer_inference": False,
        "new_training": False,
        **analyze(read_rows(args.root / "requests.jsonl"), cached, records, plan, assignments),
    }
    write_new(args.output, result)
    (args.root / "status.json").write_text(
        json.dumps({"state": "finished", "requests": count}) + "\n"
    )
    print(json.dumps(result["paired_development_comparisons"], indent=2), flush=True)


if __name__ == "__main__":
    main()
