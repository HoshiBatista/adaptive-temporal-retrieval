"""Sequential, warm, complete local GPU request timing on Company validation only."""

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.error_decomposition import char_trigrams
from temporalproof.evaluation.pilot import write_rows
from temporalproof.evaluation.rerank_finetune import latency_summary
from temporalproof.evaluation.transfer_t1 import TransferConfig, frozen_inputs
from temporalproof.evaluation.var_ce import families_to_score, family_rerank, fused_scores
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.korean_bm25 import KiwiTokenizer, TokenizedBM25
from temporalproof.retrieval.portable_device import device_profile
from temporalproof.retrieval.version_families import families_from_pairs, pair_similarities
from temporalproof.routing.adaptive import feature_row, matrix, score_router, version_features
from temporalproof.routing.features import extract_features
from temporalproof.training.listwise import rerank


def main():
    import torch

    from temporalproof.retrieval.portable_encoder import PortableE5
    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--include-global-fused",
        action="store_true",
        help="add frozen alpha global fusion; validation only, independent CE head100 request",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output exists")
    config = TransferConfig.model_validate_json(args.config.read_text())
    if config.device != "cuda" or not config.family_router_run:
        parser.error("needs frozen CUDA family-router config")
    inputs = frozen_inputs(config, allow_smoke=False)
    source = source_snapshot(Path.cwd())
    started_at = datetime.now(UTC).isoformat()
    protocol_sha256 = (
        sha256_file(Path("docs/global_fusion_latency_protocol.md"))
        if args.include_global_fused
        else None
    )
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    by_id = {r.index: r for r in records}
    ids = sorted(split.query_ids("validation"))
    docs = sorted((d for r in records for d in r.docs_ko), key=lambda d: d.global_doc_id)
    doc_ids = np.array([d.global_doc_id for d in docs])
    doc_map = {d.global_doc_id: d for d in docs}
    r2, r3 = inputs["r2b"]["config"], inputs["r3"]["config"]
    args.output_dir.mkdir(parents=True)
    started = time.perf_counter()
    kiwi = TokenizedBM25(docs, KiwiTokenizer())
    index_seconds = time.perf_counter() - started
    load_started = time.perf_counter()
    encoder = PortableE5(inputs["r2b_checkpoint"], device="cuda", seed=config.seed)
    ce = PortableCrossEncoder(inputs["r3_checkpoint"], device="cuda", seed=config.seed)
    if (
        encoder.weights_sha256 != inputs["r2b_checkpoint_sha256"]
        or ce.weights_sha256 != inputs["r3_checkpoint_sha256"]
    ):
        raise ValueError("checkpoint changed")
    load_seconds = time.perf_counter() - load_started
    encode_started = time.perf_counter()
    corpus = encoder.encode(
        [d.text for d in docs],
        kind="passage",
        max_length=r2["passage_inference_max_length"],
        batch_size=r2["inference_batch_size"],
    )
    corpus_encoding_seconds = time.perf_counter() - encode_started
    setup_seconds = time.perf_counter() - started
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    params = inputs["family_router"]
    threshold = params["budget_thresholds"][str(config.router_budget)]
    density_threshold = params["rule_thresholds"]["rule_near_duplicate_density"][
        str(config.router_budget)
    ]
    modes = ("fast", "full_ce", "var_ce", "family_router", "density_rule")
    if args.include_global_fused:
        modes += ("global_fused",)

    def ranked(scores):
        return [
            Hit(int(doc_ids[i]), float(scores[i]))
            for i in np.lexsort((doc_ids, -scores))[: r2["candidate_depth"]]
        ]

    def request(q, mode):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        record = by_id[q]
        lexical = ranked(kiwi.scores(record.query_ko))
        vector = encoder.encode(
            [record.query_ko], kind="query", max_length=r2["query_max_length"], batch_size=1
        )
        dense = ranked((vector @ corpus.T)[0])
        fused = reciprocal_rank_fusion([lexical, dense], r2["candidate_depth"], r2["rrf_offset"])
        fast = [h.doc_id for h in fused]
        deep = mode in ("full_ce", "var_ce", "global_fused")
        if mode in ("family_router", "density_rule"):
            base = extract_features(
                record.query_ko,
                record.query_insert_time,
                lexical[:100],
                dense[:100],
                fused[:100],
                doc_map,
            )
            extra = version_features(record.query_ko, [doc_map[d].text for d in fast[:10]])
            if mode == "family_router":
                deep = bool(score_router(params, matrix([feature_row(base, extra)]))[0] > threshold)
            else:
                deep = extra["top10_mean_pairwise_jaccard"] > density_threshold
        ranking, pairs = fast, 0
        if deep and mode in ("full_ce", "global_fused"):
            head = fast[: config.rerank_depth]
            values, _ = ce.score(
                record.query_ko,
                [doc_map[d].text for d in head],
                max_length=r3["pair_max_length"],
                batch_size=r3["inference_batch_size"],
            )
            if mode == "global_fused":
                scores = fused_scores(
                    head,
                    [0] * len(head),
                    dict(zip(head, values.tolist(), strict=True)),
                    config.var_alpha,
                )
                # Same global normalization and stable fast-position ties as FC.
                ranking = sorted(head, key=lambda d: -scores[d]) + fast[len(head) :]
            else:
                ranking = rerank(fast, values.tolist(), config.rerank_depth)
            pairs = len(head)
        elif deep:
            head = fast[: config.family_depth]
            labels = families_from_pairs(
                len(head),
                pair_similarities([char_trigrams(doc_map[d].text) for d in head]),
                config.var_tau,
            )
            selected = families_to_score(labels, config.touch_top, config.min_family_size)
            members = [d for d, lab in zip(head, labels, strict=True) if lab in selected]
            scores = {}
            if members:
                values, _ = ce.score(
                    record.query_ko,
                    [doc_map[d].text for d in members],
                    max_length=r3["pair_max_length"],
                    batch_size=r3["inference_batch_size"],
                )
                scores = dict(zip(members, values.tolist(), strict=True))
            ranking = (
                family_rerank(
                    head, labels, selected, fused_scores(head, labels, scores, config.var_alpha)
                )
                + fast[config.family_depth :]
            )
            pairs = len(members)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        return {
            "query_id": q,
            "method": mode,
            "seconds": elapsed,
            "routed": deep,
            "pairs": pairs,
            "fast_ranking": fast,
            "ranking": ranking,
        }

    # Warm all paths; no measurements or labels used to choose requests.
    for q in ids[:3]:
        for mode in modes:
            request(q, mode)
    rows = []
    for i, q in enumerate(ids):
        order = modes[i % len(modes) :] + modes[: i % len(modes)]
        group_rows = [request(q, mode) for mode in order]
        if any(r["fast_ranking"] != group_rows[0]["fast_ranking"] for r in group_rows):
            raise ValueError("method candidate parity failed")
        rows.extend(group_rows)
        if (i + 1) % 50 == 0:
            print(f"complete requests {i + 1}/{len(ids)} x {len(modes)}", flush=True)
    write_rows(args.output_dir / "predictions.jsonl", rows)
    # Quality is paired with the measured online batch=1 rankings, not cached batch=64 scores.
    from temporalproof.evaluation.dense_finetune import metrics

    cached = {}
    candidate_path = Path(config.r2b_run) / "candidates_e5_ft_hybrid.jsonl"
    for line in candidate_path.read_text().splitlines():
        row = json.loads(line)
        cached[row["query_id"]] = row["ranking"]
    summaries = {}
    for mode in modes:
        subset = [r for r in rows if r["method"] == mode]
        scores = [
            metrics(r["ranking"], set(by_id[r["query_id"]].gold_docs_final_global)) for r in subset
        ]
        summaries[mode] = {
            "latency": latency_summary([r["seconds"] for r in subset]),
            "sequential_requests_per_second": len(subset) / sum(r["seconds"] for r in subset),
            "routed_fraction": float(np.mean([r["routed"] for r in subset])),
            "mean_pairs": float(np.mean([r["pairs"] for r in subset])),
            "quality": {k: float(np.mean([s[k] for s in scores])) for k in scores[0]},
            "cached_batch64_candidate_mismatches": sum(
                r["fast_ranking"] != cached[r["query_id"]] for r in subset
            ),
        }
    summary = {
        "stage": "GPU_REQUEST_LATENCY",
        "include_global_fused": args.include_global_fused,
        "protocol_sha256": protocol_sha256,
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "source": source,
        "device_profile": device_profile(torch, "cuda"),
        "checkpoint_sha256": {name: inputs[f"{name}_checkpoint_sha256"] for name in ("r2b", "r3")},
        "config": config.model_dump(),
        "config_sha256": sha256_file(args.config),
        "setup_seconds": setup_seconds,
        "lexical_index_seconds": index_seconds,
        "model_load_seconds": load_seconds,
        "corpus_encoding_seconds": corpus_encoding_seconds,
        "torch": torch.__version__,
        "torch_cpu_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "concurrency": 1,
        "warmup_requests_per_method": 3,
        "query_count": len(ids),
        "method_order": "rotated by sorted query ordinal",
        "methods": summaries,
        "gpu": torch.cuda.get_device_name(0),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "scope": "local complete warm request, resident E5+CE; no HTTP, no concurrent load",
        "inputs": inputs["hashes"],
        "source_snapshot_sha256": source["source_snapshot_sha256"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
