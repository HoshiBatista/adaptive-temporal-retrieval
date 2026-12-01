"""R3: listwise fine-tuning of the pinned mMARCO MiniLM cross-encoder; validation rerank.

Training uses train-fit queries only, with R2b's negative policy over Kiwi BM25 candidates.
The epoch is chosen on R2b's internal-dev train groups. Validation is scored once for the
zero-shot and selected models over R2b's frozen fine-tuned-hybrid top candidates. A
record-local version-selection diagnostic and per-query deep-path latency are recorded
for the later router. The test partition is never loaded for labels.
"""

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    REVISION,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, normalize, verify_split
from temporalproof.data.timelyqa import DatasetError, QueryRecord
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.dense_finetune import contrast, metrics
from temporalproof.evaluation.metrics import ndcg_at_k
from temporalproof.retrieval.korean_bm25 import KiwiTokenizer, TokenizedBM25
from temporalproof.retrieval.portable_device import device_profile
from temporalproof.retrieval.reranker import MINILM
from temporalproof.training.contrastive import (
    FinetuneConfig,
    build_examples,
    internal_dev_groups,
    make_batches,
)
from temporalproof.training.listwise import RerankConfig, full_width, rerank, train_epoch

STAGE = "R3"
SPLIT_SHA256 = "4aab958538041f019363a8ffcc5c5d15d030ebe408d869c17063bf9c3c566fa7"
FAST = "fast_e5_ft_hybrid"
PRIMARY = ("ce_ft", FAST)
SECONDARY = (("ce_zero_shot", FAST), ("ce_ft", "ce_zero_shot"))


def load_first_stage(
    r2b_dir: Path, expected: set[int], config: RerankConfig, *, allow_smoke: bool = False
) -> dict:
    """Frozen R2b full-run candidates; refuse smoke runs or mismatched internal dev."""
    summary = json.loads((r2b_dir / "summary.json").read_text())
    if summary.get("stage") != "R2b" or (summary.get("smoke") and not allow_smoke):
        raise DatasetError("R3 needs a completed, non-smoke R2b run")
    r2b = summary["config"]
    if (r2b["seed"], r2b["internal_dev_modulus"]) != (config.seed, config.internal_dev_modulus):
        raise DatasetError("R3 internal dev must equal R2b internal dev")
    if r2b["candidate_depth"] < config.rerank_depth:
        raise DatasetError("R2b candidates are shallower than the rerank depth")
    path = r2b_dir / "candidates_e5_ft_hybrid.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    candidates = {int(r["query_id"]): [int(d) for d in r["ranking"]] for r in rows}
    if set(candidates) != expected or len(candidates) != len(rows):
        raise DatasetError("R2b candidate queries differ from internal dev + validation")
    return {
        "candidates": candidates,
        "candidates_sha256": sha256_file(path),
        "summary_sha256": sha256_file(r2b_dir / "summary.json"),
        "selected_epoch": summary["selected_epoch"],
        "selected_checkpoint_sha256": summary["selected_checkpoint_sha256"],
    }


def pool_ndcg(record: QueryRecord, scores: Sequence[float]) -> dict[str, float]:
    """Record-local version selection (R1 oracle pool); diagnostic only."""
    ids = [d.global_doc_id for d in record.docs_ko]
    ranked = rerank(ids, scores, len(ids))
    gold = set(record.gold_docs_final_global)
    return {
        "pool_ndcg_at_10": ndcg_at_k(ranked, gold, 10),
        "pool_success_at_1": float(ranked[0] in gold),
    }


def pool_contrast_rows(rows: Sequence[dict]) -> list[dict]:
    """Expose pool metrics under the ranking-metric names that `contrast` expects."""
    return [
        {
            "query_id": row["query_id"],
            **{
                arm: {"ndcg_at_10": v["pool_ndcg_at_10"], "success_at_1": v["pool_success_at_1"]}
                for arm, v in row["pool"].items()
            },
        }
        for row in rows
    ]


def latency_summary(seconds: Sequence[float]) -> dict[str, float]:
    ms = 1000 * np.asarray(seconds)
    return {
        "mean_ms": float(ms.mean()),
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "queries": len(ms),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--r2b-dir", type=Path, required=True, help="completed R2b output")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="pipeline check: 64 fit queries, 3 steps, 1 epoch, 20 dev/validation queries",
    )
    parser.add_argument(
        "--device", choices=("mps", "cpu", "cuda"), help="smoke-only device override"
    )
    args = parser.parse_args(argv)
    config = RerankConfig.model_validate_json(args.config.read_text())
    if args.device and not args.smoke:
        parser.error("--device overrides are for smoke runs; set the device in the config")
    if args.smoke:
        config = config.model_copy(update={"max_epochs": 1, "device": args.device or config.device})
    split_hash = sha256_file(args.split)
    if split_hash != SPLIT_SHA256:
        parser.error("R3 requires the frozen Company Policies split")
    split = SplitManifest.model_validate_json(args.split.read_text())
    records = load_archive_records(args.archive)
    verify_split(split, records, ARCHIVE_SHA256)

    by_id = {r.index: r for r in records}
    train_ids = split.query_ids("train")
    dev_set = internal_dev_groups(split.groups["train"], config.seed, config.internal_dev_modulus)
    fit_ids = [q for q in train_ids if q not in dev_set]
    dev_ids = [q for q in train_ids if q in dev_set]
    validation_ids = split.query_ids("validation")
    first_stage = load_first_stage(
        args.r2b_dir, set(dev_ids) | set(validation_ids), config, allow_smoke=args.smoke
    )
    if args.smoke:
        fit_ids, dev_ids, validation_ids = fit_ids[:64], dev_ids[:20], validation_ids[:20]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    log = (args.output_dir / "log.txt").open("x", encoding="utf-8")

    def note(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    import torch
    from transformers import get_linear_schedule_with_warmup

    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    documents = sorted((d for r in records for d in r.docs_ko), key=lambda d: d.global_doc_id)
    doc_ids = np.array([d.global_doc_id for d in documents], dtype=np.int64)
    passage_text = {d.global_doc_id: d.text for d in documents}
    text_key = {d.global_doc_id: normalize(d.text) for d in documents}
    relevant = {q: set(by_id[q].gold_docs_final_global) for q in fit_ids + dev_ids + validation_ids}
    groups = {}
    for partition in ("train", "validation"):
        groups |= {q: f"{partition}:{min(g)}" for g in split.groups[partition] for q in g}
    candidates = first_stage["candidates"]
    note(f"fit={len(fit_ids)} internal_dev={len(dev_ids)} validation={len(validation_ids)}")

    started = time.perf_counter()
    kiwi = TokenizedBM25(documents, KiwiTokenizer())
    fit_rankings = {}
    for q in fit_ids:
        scores = kiwi.scores(by_id[q].query_ko)
        fit_rankings[q] = [int(doc_ids[i]) for i in np.lexsort((doc_ids, -scores))[:100]]
    note(f"Kiwi BM25 fit candidates in {time.perf_counter() - started:.1f}s")

    def score_queries(model, ids: Sequence[int]) -> tuple[dict, dict, list[float]]:
        reranked, pools, seconds = {}, {}, []
        for q in ids:
            head = candidates[q][: config.rerank_depth]
            values, elapsed = model.score(
                by_id[q].query_ko,
                [passage_text[d] for d in head],
                max_length=config.pair_max_length,
                batch_size=config.inference_batch_size,
            )
            seconds.append(elapsed)
            reranked[q] = rerank(candidates[q], values.tolist(), config.rerank_depth)
            local = [passage_text[d.global_doc_id] for d in by_id[q].docs_ko]
            local_scores, _ = model.score(
                by_id[q].query_ko,
                local,
                max_length=config.pair_max_length,
                batch_size=config.inference_batch_size,
            )
            pools[q] = pool_ndcg(by_id[q], local_scores.tolist())
        model.release_cache()
        return reranked, pools, seconds

    def dev_ndcg(reranked: Mapping[int, list[int]]) -> float:
        return float(np.mean([ndcg_at_k(reranked[q], relevant[q], 10) for q in dev_ids]))

    model = PortableCrossEncoder(device=config.device, seed=config.seed)
    started = time.perf_counter()
    zero_dev, _, _ = score_queries(model, dev_ids)
    epochs = [{"epoch": 0, "internal_dev_ndcg_at_10": dev_ndcg(zero_dev)}]
    fast_dev = float(np.mean([ndcg_at_k(candidates[q], relevant[q], 10) for q in dev_ids]))
    note(
        f"epoch 0 internal-dev rerank nDCG@10 {epochs[0]['internal_dev_ndcg_at_10']:.4f} "
        f"(fast {fast_dev:.4f}) in {time.perf_counter() - started:.1f}s"
    )

    mining = FinetuneConfig(
        seed=config.seed,
        sibling_negatives=config.sibling_negatives,
        rank_negatives=config.rank_negatives,
        negative_max_rank=config.negative_max_rank,
    )
    queries = {q: by_id[q].query_ko for q in fit_ids}
    siblings = {q: [d.global_doc_id for d in by_id[q].docs_ko] for q in fit_ids}

    def examples_for(epoch: int):
        built = build_examples(queries, relevant, siblings, fit_rankings, text_key, mining, epoch)
        return full_width(built), len(built)

    steps_per_epoch = math.ceil(len(examples_for(1)[0]) / config.batch_groups)
    if args.smoke:
        steps_per_epoch = 3
    total_steps = steps_per_epoch * config.max_epochs
    model.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(
        model.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(config.warmup_fraction * total_steps), total_steps
    )

    def step(loss) -> None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        model.release_cache()

    def logits(pair_queries: list[str], pair_passages: list[str]):
        return model.logits(
            pair_queries,
            pair_passages,
            max_length=config.pair_max_length,
            chunk_size=config.train_forward_chunk,
            pad_multiple=config.train_pad_multiple,
        )

    def progress(done: int, loss: float) -> None:
        if done % 20 == 0:
            note(f"  step {done}/{steps_per_epoch} loss {loss:.4f}")

    timings: dict[str, float] = {}
    for epoch in range(1, config.max_epochs + 1):
        examples, built = examples_for(epoch)
        batches = make_batches(examples, config.batch_groups, config.seed, epoch)
        batches = batches[:steps_per_epoch]
        model.model.train()
        started = time.perf_counter()
        losses = train_epoch(batches, logits, passage_text, step, progress)
        timings[f"train_epoch_{epoch}_seconds"] = time.perf_counter() - started
        checkpoint = model.save(args.output_dir / f"checkpoint_epoch{epoch}")
        reranked, _, _ = score_queries(model, dev_ids)
        epochs.append(
            {
                "epoch": epoch,
                "steps": len(batches),
                "groups": len(examples),
                "groups_dropped_short_pool": built - len(examples),
                "mean_loss": float(np.mean(losses)),
                "first_loss": losses[0],
                "last_loss": losses[-1],
                "checkpoint_sha256": checkpoint,
                "internal_dev_ndcg_at_10": dev_ndcg(reranked),
            }
        )
        note(
            f"epoch {epoch}: {len(batches)} steps, mean loss {np.mean(losses):.4f}, "
            f"internal-dev nDCG@10 {epochs[-1]['internal_dev_ndcg_at_10']:.4f}, "
            f"{timings[f'train_epoch_{epoch}_seconds']:.1f}s"
        )

    trained = [e for e in epochs if e["epoch"] > 0]
    selected = max(trained, key=lambda e: (e["internal_dev_ndcg_at_10"], -e["epoch"]))
    note(f"selected epoch {selected['epoch']} by internal-dev only")
    optimizer.state.clear()
    model.model.to("cpu")
    model.release_cache()

    zero_shot = PortableCrossEncoder(device=config.device, seed=config.seed)
    zs_validation, zs_pools, _ = score_queries(zero_shot, validation_ids)
    del zero_shot
    tuned = PortableCrossEncoder(
        args.output_dir / f"checkpoint_epoch{selected['epoch']}",
        device=config.device,
        seed=config.seed,
    )
    if tuned.weights_sha256 != selected["checkpoint_sha256"]:
        raise DatasetError("reloaded checkpoint differs from the selected epoch")
    ft_validation, ft_pools, ft_seconds = score_queries(tuned, validation_ids)
    # Router training data (R4): selected-model outcomes on internal dev, which neither the
    # encoder nor the cross-encoder was fitted on. Validation is never used for fitting.
    ft_dev, ft_dev_pools, ft_dev_seconds = score_queries(tuned, dev_ids)
    dev_rows = [
        {
            "query_id": q,
            FAST: metrics(candidates[q], relevant[q]),
            "ce_ft": metrics(ft_dev[q], relevant[q]),
            "pool": {"ce_ft": ft_dev_pools[q]},
            "deep_rerank_seconds": seconds,
        }
        for q, seconds in zip(dev_ids, ft_dev_seconds, strict=True)
    ]

    arms = {FAST: candidates, "ce_zero_shot": zs_validation, "ce_ft": ft_validation}
    rows = [
        {
            "query_id": q,
            **{arm: metrics(lists[q], relevant[q]) for arm, lists in arms.items()},
            "pool": {"ce_zero_shot": zs_pools[q], "ce_ft": ft_pools[q]},
            "deep_rerank_seconds": seconds,
        }
        for q, seconds in zip(validation_ids, ft_seconds, strict=True)
    ]
    labels = [groups[q] for q in validation_ids]
    pool_rows = pool_contrast_rows(rows)
    results = {
        "query_count": len(rows),
        "group_count": len(set(labels)),
        "means": {
            arm: {m: float(np.mean([r[arm][m] for r in rows])) for m in rows[0][arm]}
            for arm in arms
        },
        "primary": contrast(rows, labels, *PRIMARY, config.seed),
        "secondary": {
            f"{a}_vs_{b}": contrast(rows, labels, a, b, config.seed) for a, b in SECONDARY
        },
        "version_selection_pool": contrast(pool_rows, labels, "ce_ft", "ce_zero_shot", config.seed),
        "deep_rerank_latency": latency_summary(ft_seconds),
    }
    dev_summary = {
        "query_count": len(dev_rows),
        "means": {
            arm: {m: float(np.mean([r[arm][m] for r in dev_rows])) for m in dev_rows[0][arm]}
            for arm in (FAST, "ce_ft")
        },
        "deep_rerank_latency": latency_summary(ft_dev_seconds),
        "use": "router fitting data for R4; also the epoch-selection set (selection bias noted)",
    }
    with (args.output_dir / "validation_per_query.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    with (args.output_dir / "internal_dev_per_query.jsonl").open("x") as stream:
        for row in dev_rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    source = source_snapshot(Path.cwd())
    summary = {
        "stage": STAGE,
        "device_profile": device_profile(torch, config.device),
        "smoke": args.smoke,
        "revision": REVISION,
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": split_hash,
        "config": config.model_dump(),
        "config_file_sha256": sha256_file(args.config),
        "base_model": {"model_id": MINILM.model_id, "revision": MINILM.revision},
        "first_stage": {k: v for k, v in first_stage.items() if k != "candidates"},
        "source_snapshot_sha256": source["source_snapshot_sha256"],
        "git_commit": source["git_commit"],
        "git_dirty": source["git_dirty"],
        "torch": torch.__version__,
        "device": config.device,
        "fit_query_count": len(fit_ids),
        "internal_dev_query_count": len(dev_ids),
        "internal_dev_fast_ndcg_at_10": fast_dev,
        "epoch_selection": "max internal-dev rerank nDCG@10 over trained epochs; ties earlier",
        "epochs": epochs,
        "selected_epoch": selected["epoch"],
        "training_negative_source": "Kiwi BM25 top100 + record siblings (R2b policy)",
        "truncated_pairs_cumulative": tuned.truncated_pairs,
        "timings": timings,
        "latency_scope": "per query: tokenization + MPS forward of rerank_depth pairs + sync",
        "test_partition_analyzed": False,
        "primary_contrast": f"{PRIMARY[0]} minus {PRIMARY[1]} on validation",
        "validation": results,
        "internal_dev_selected_model": dev_summary,
    }
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    note(json.dumps(results["primary"]["ndcg_at_10"]))
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
