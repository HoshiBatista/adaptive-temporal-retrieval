"""NC3-L: fresh selective-prefix GPU scores, parity and incremental operation latency."""

import argparse
import json
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.budget_pilot import BUDGETS, prefix_fusion
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.nested_router import load_fold
from temporalproof.evaluation.pilot import read_rows
from temporalproof.evaluation.rerank_finetune import latency_summary
from temporalproof.evaluation.var_ce import fused_scores
from temporalproof.retrieval.portable_device import device_profile
from temporalproof.retrieval.reranker import MINILM
from temporalproof.training.nested_plan import NestedConfig, load_plan

PROTOCOL = Path("docs/nc3_selective_k_protocol.md")
PREFIXES = BUDGETS[1:]


def selective_fusion(fast, logits, k):
    """Consume exactly the selected prefix's logits; no uncomputed scores required."""
    if k not in PREFIXES or len(fast) < 100 or len(set(fast)) != len(fast):
        raise ValueError("invalid selective prefix")
    if set(logits) != set(fast[:k]) or not np.isfinite(list(logits.values())).all():
        raise ValueError("exactly K finite aligned logits required")
    head = fast[:k]
    scores = fused_scores(head, [0] * k, logits, 0.25)
    return sorted(head, key=lambda d: -scores[d]) + list(fast[k:])


def method_order(query_position, sweep):
    if sweep not in (0, 1) or query_position < 0:
        raise ValueError("invalid sweep/position")
    shift = query_position % len(PREFIXES)
    order = PREFIXES[shift:] + PREFIXES[:shift]
    return order if sweep == 0 else order[::-1]


def summarize(traces, cached, records):
    output = {}
    for k in PREFIXES:
        rows = [r for r in traces if r["k"] == k]
        if len(rows) != 2 * len(cached) or {(r["sweep"], r["query_id"]) for r in rows} != {
            (s, q) for s in range(2) for q in cached
        }:
            raise ValueError("incomplete/duplicate measured request coverage")
        metrics, deltas, diffs = [], [], []
        full_matches = top_matches = repeat_matches = 0
        first = {}
        for row in rows:
            q = row["query_id"]
            old = cached[q]
            fast = old["rankings"]["fast"]
            logits = {d: old["ce_logits"][str(d)] for d in fast[:100]}
            expected = prefix_fusion(fast, logits, k)
            fresh = row["ranking"]
            if fresh != selective_fusion(fast, dict(zip(fast[:k], row["logits"], strict=True)), k):
                raise ValueError("trace rank/logit disagreement")
            gold = set(records[q].gold_docs_final_global)
            value = ndcg_at_k(fresh, gold, 10)
            metrics.append([value, recall_at_k(fresh, gold, 10), recall_at_k(fresh, gold, 100)])
            deltas.append(value - ndcg_at_k(expected, gold, 10))
            diffs.append(
                max(abs(v - logits[d]) for d, v in zip(fast[:k], row["logits"], strict=True))
            )
            full_matches += fresh == expected
            top_matches += fresh[:10] == expected[:10]
            if row["sweep"] == 0:
                first[q] = fresh
            else:
                repeat_matches += fresh == first[q]
        seconds = [r["seconds"] for r in rows]
        output[str(k)] = {
            "requests": len(rows),
            "unique_queries": len(cached),
            "mean_ce_pairs": k,
            "ndcg_at_10": float(np.mean(metrics, axis=0)[0]),
            "recall_at_10": float(np.mean(metrics, axis=0)[1]),
            "recall_at_100": float(np.mean(metrics, axis=0)[2]),
            "incremental_latency": latency_summary(seconds),
            "sequential_operations_per_second": len(rows) / sum(seconds),
            "ce_pairs_per_second": k * len(rows) / sum(seconds),
            "per_sweep": {
                str(s): latency_summary([r["seconds"] for r in rows if r["sweep"] == s])
                for s in range(2)
            },
            "exact_full_rank_matches_vs_cached": full_matches,
            "exact_top10_matches_vs_cached": top_matches,
            "max_abs_prefix_logit_difference_vs_cached": max(diffs),
            "mean_ndcg_delta_vs_cached": float(np.mean(deltas)),
            "max_abs_ndcg_delta_vs_cached": float(np.max(np.abs(deltas))),
            "sweep2_exact_full_rank_matches_vs_sweep1": repeat_matches,
        }
    return output


def main():
    import torch

    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    setup_started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/nc3_selective_k_v1"))
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/results/nc3_selective_k_v1.json")
    )
    args = parser.parse_args()
    if args.root.exists() or args.output.exists():
        parser.error("output already exists")
    if not torch.cuda.is_available():
        parser.error("CUDA required; no CPU fallback")
    config = NestedConfig.model_validate_json(
        Path("configs/experiments/router_nested_cuda_v1.json").read_text()
    )
    plan = load_plan(config)
    r3 = json.loads(Path(config.r3_config).read_text())
    if r3["pair_max_length"] != 384 or r3["inference_batch_size"] != 64:
        raise ValueError("original N1 inference settings differ from frozen protocol")
    _, summary = load_fold(config, plan, "outer")
    upstream = Path(config.root) / "outer"
    committed = json.loads(
        Path("experiments/results/router_nested_cuda_v1/manifest.json").read_text()
    )
    if (
        sha256_file(upstream / "summary.json") != committed["upstream_summary_sha256"]["outer"]
        or sha256_file(upstream / "predictions.jsonl") != summary["predictions_sha256"]
    ):
        raise ValueError("original N1 outer provenance changed")
    predictions = read_rows(upstream / "predictions.jsonl")
    if [r["query_id"] for r in predictions] != plan["outer_ids"]:
        raise ValueError("outer prediction partition mismatch")
    cached = {r["query_id"]: r for r in predictions}
    archive = load_archive_records(DEFAULT_ARCHIVE)
    records = {r.index: r for r in archive if r.index in cached}
    texts = {d.global_doc_id: d.text for r in archive for d in r.docs_ko}
    del archive
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        raise ValueError("commit source/protocol before GPU measurement")
    protocol_hash = sha256_file(PROTOCOL)
    write_new(
        args.root / "manifest.json",
        {
            "started_at": datetime.now(UTC).isoformat(),
            **source,
            "protocol_sha256": protocol_hash,
            "plan_sha256": config.plan_sha256,
            "outer_summary_sha256": sha256_file(upstream / "summary.json"),
            "outer_predictions_sha256": sha256_file(upstream / "predictions.jsonl"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "environment": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "TOKENIZERS_PARALLELISM",
                    "HF_HUB_OFFLINE",
                    "TRANSFORMERS_OFFLINE",
                )
            },
            "torch_cpu_threads": torch.get_num_threads(),
        },
    )
    tick = time.perf_counter()
    ce = PortableCrossEncoder(upstream / "r3_checkpoint", device="cuda", seed=1729)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - tick
    if ce.weights_sha256 != summary["r3_checkpoint_sha256"]:
        raise ValueError("loaded checkpoint mismatch")

    def request(q, k):
        torch.cuda.synchronize()
        started = time.perf_counter()
        fast = cached[q]["rankings"]["fast"]
        values, _ = ce.score(
            records[q].query_ko, [texts[d] for d in fast[:k]], max_length=384, batch_size=64
        )
        ranking = selective_fusion(fast, dict(zip(fast[:k], values.tolist(), strict=True)), k)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        return {
            "query_id": q,
            "k": k,
            "seconds": seconds,
            "logits": values.tolist(),
            "ranking": ranking,
        }

    warmup_started = time.perf_counter()
    for q in plan["outer_ids"][:3]:
        for k in PREFIXES:
            request(q, k)
    warmup_seconds = time.perf_counter() - warmup_started
    setup_seconds = time.perf_counter() - setup_started
    torch.cuda.reset_peak_memory_stats()
    count = 0
    started = time.perf_counter()
    with (args.root / "requests.jsonl").open("x") as stream:
        for sweep in range(2):
            for position, q in enumerate(plan["outer_ids"]):
                for k in method_order(position, sweep):
                    row = request(q, k) | {"sweep": sweep}
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    count += 1
                if (position + 1) % 40 == 0 or position + 1 == len(cached):
                    status = {
                        "sweep": sweep,
                        "queries_done": position + 1,
                        "measured_requests": count,
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                    (args.root / "status.json").write_text(json.dumps(status) + "\n")
                    print(json.dumps(status), flush=True)
    if (
        source_snapshot(Path.cwd())["source_snapshot_sha256"] != source["source_snapshot_sha256"]
        or sha256_file(PROTOCOL) != protocol_hash
    ):
        raise ValueError("source/protocol drift during measurement")
    result = {
        "stage": "NC3_SELECTIVE_K_GPU_INCREMENTAL_LATENCY",
        "scope": "historically observed N1 outer408 development; fixed cached fast candidates",
        "timing_scope": "incremental CE+fusion only; excludes fast retrieval/router/model load/I-O",
        "concurrency": 1,
        "passes": 2,
        "warmup_calls_per_k": 3,
        "finished_at": datetime.now(UTC).isoformat(),
        "source_commit": source["git_commit"],
        "source_snapshot_sha256": source["source_snapshot_sha256"],
        "protocol_sha256": protocol_hash,
        "manifest_sha256": sha256_file(args.root / "manifest.json"),
        "trace_sha256": sha256_file(args.root / "requests.jsonl"),
        "outer_summary_sha256": sha256_file(upstream / "summary.json"),
        "r3_checkpoint_sha256": ce.weights_sha256,
        "tokenizer_model_id": MINILM.model_id,
        "tokenizer_revision": MINILM.revision,
        "tokenizer_sha256": MINILM.assets["tokenizer.json"][1],
        "hardware": device_profile(torch, "cuda"),
        "resident_models": "R3 cross-encoder only",
        "max_length": 384,
        "batch_size": 64,
        "truncation": "only_second",
        "padding": "dynamic_per_batch",
        "attention": "eager",
        "alpha": 0.25,
        "model_load_seconds": load_seconds,
        "warmup_seconds": warmup_seconds,
        "setup_seconds_including_load_and_warmup": setup_seconds,
        "cached_fast_ndcg_at_10": float(
            np.mean(
                [
                    ndcg_at_k(r["rankings"]["fast"], set(records[q].gold_docs_final_global), 10)
                    for q, r in cached.items()
                ]
            )
        ),
        "validation_test_transfer_inference": False,
        "adaptive_policy_latency_measured": False,
        "prefixes": summarize(read_rows(args.root / "requests.jsonl"), cached, records),
    }
    write_new(args.output, result)
    (args.root / "status.json").write_text(
        json.dumps({"state": "finished", "requests": count}) + "\n"
    )
    print(json.dumps(result["prefixes"], indent=2), flush=True)


if __name__ == "__main__":
    main()
