"""R2b: in-domain contrastive fine-tuning of pinned E5-small on train; validation scoring.

Epoch selection uses a hash-selected internal-dev subset of *train groups* only. Validation
metrics are computed once, for the selected epoch and the frozen baselines. The test
partition is never loaded for labels.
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
from temporalproof.data.splits import (
    DEFAULT_SPLIT,
    SplitManifest,
    normalize,
    select_queries,
    verify_split,
)
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.korean_bm25 import TOKENIZER_VERSION, KiwiTokenizer, TokenizedBM25
from temporalproof.retrieval.portable_device import device_profile
from temporalproof.routing.cross_validation import grouped_interval
from temporalproof.training.contrastive import (
    FinetuneConfig,
    build_examples,
    internal_dev_groups,
    make_batches,
    train_epoch,
)

STAGE = "R2b"
SPLIT_SHA256 = "4aab958538041f019363a8ffcc5c5d15d030ebe408d869c17063bf9c3c566fa7"
M2_VALIDATION100_DENSE_NDCG = 0.150042  # CUDA FP32 reference from M2, 6 decimals
BOOTSTRAP_SAMPLES = 2000
TRAIN_FORWARD_CHUNK = 64  # memory only: separate checkpointed forwards, same function
TRAIN_PAD_MULTIPLE = 32  # memory only: fewer MPS shapes; masked pooling ignores padding
CUTOFFS = (10, 100, 300)
PRIMARY = ("e5_ft_hybrid", "e5_zero_shot_hybrid")
SECONDARY = (
    ("e5_ft_dense", "e5_zero_shot_dense"),
    ("e5_ft_dense", "kiwi_bm25"),
    ("e5_ft_hybrid", "kiwi_bm25"),
)


def dense_rankings(
    query_vectors: np.ndarray, corpus: np.ndarray, doc_ids: np.ndarray, depth: int
) -> list[list[Hit]]:
    rankings = []
    for scores in query_vectors @ corpus.T:
        order = np.lexsort((doc_ids, -scores))[:depth]
        rankings.append([Hit(int(doc_ids[i]), float(scores[i])) for i in order])
    return rankings


def metrics(ranking: Sequence[int], relevant: set[int]) -> dict[str, float]:
    result = {"ndcg_at_10": ndcg_at_k(ranking, relevant, 10)}
    result |= {f"recall_at_{k}": recall_at_k(ranking, relevant, k) for k in CUTOFFS}
    return result


def contrast(rows, labels, candidate, control, seed) -> dict:
    out = {}
    for metric in rows[0][candidate]:
        a = np.array([r[control][metric] for r in rows])
        b = np.array([r[candidate][metric] for r in rows])
        out[metric] = {
            control: float(a.mean()),
            candidate: float(b.mean()),
            "delta": float((b - a).mean()),
            "paired_group_95_interval": grouped_interval(b - a, labels, seed, BOOTSTRAP_SAMPLES),
        }
    delta = [r[candidate]["ndcg_at_10"] - r[control]["ndcg_at_10"] for r in rows]
    out["ndcg_gains_regressions_unchanged"] = [
        sum(d > 1e-12 for d in delta),
        sum(d < -1e-12 for d in delta),
        sum(abs(d) <= 1e-12 for d in delta),
    ]
    return out


def score_arms(
    query_ids: Sequence[int],
    relevant: Mapping[int, set[int]],
    arms: Mapping[str, Mapping[int, Sequence[int]]],
) -> list[dict]:
    return [
        {"query_id": q, **{arm: metrics(lists[q], relevant[q]) for arm, lists in arms.items()}}
        for q in query_ids
    ]


def fuse(lexical: Sequence[Hit], dense: Sequence[Hit], config: FinetuneConfig) -> list[int]:
    fused = reciprocal_rank_fusion([lexical, dense], config.candidate_depth, config.rrf_offset)
    return [hit.doc_id for hit in fused]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--smoke", action="store_true", help="64 fit queries, 3 steps, 1 epoch")
    parser.add_argument(
        "--device", choices=("mps", "cpu", "cuda"), help="smoke-only device override"
    )
    args = parser.parse_args(argv)
    config = FinetuneConfig.model_validate_json(args.config.read_text())
    if args.device and not args.smoke:
        parser.error("--device overrides are for smoke runs; set the device in the config")
    if args.smoke:
        update = {"max_epochs": 1, "stop_after_epoch": None}
        config = config.model_copy(update=update | ({"device": args.device} if args.device else {}))
    split_hash = sha256_file(args.split)
    if split_hash != SPLIT_SHA256:
        parser.error("R2b requires the frozen Company Policies split")
    split = SplitManifest.model_validate_json(args.split.read_text())
    records = load_archive_records(args.archive)
    verify_split(split, records, ARCHIVE_SHA256)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    log = (args.output_dir / "log.txt").open("x", encoding="utf-8")

    def note(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    import torch
    from transformers import get_linear_schedule_with_warmup

    from temporalproof.retrieval.portable_encoder import PortableE5

    documents = sorted((d for r in records for d in r.docs_ko), key=lambda d: d.global_doc_id)
    doc_ids = np.array([d.global_doc_id for d in documents], dtype=np.int64)
    passage_text = {d.global_doc_id: d.text for d in documents}
    corpus_texts = [d.text for d in documents]
    text_key = {d.global_doc_id: normalize(d.text) for d in documents}
    train_key = config.training_key(text_key)
    by_id = {r.index: r for r in records}

    train_ids = split.query_ids("train")
    dev_set = internal_dev_groups(split.groups["train"], config.seed, config.internal_dev_modulus)
    fit_ids = [q for q in train_ids if q not in dev_set]
    dev_ids = [q for q in train_ids if q in dev_set]
    validation_ids = split.query_ids("validation")
    validation100 = select_queries(split, "validation", 100, config.seed)
    if args.smoke:
        fit_ids = fit_ids[:64]
    used = fit_ids + dev_ids + validation_ids
    relevant = {q: set(by_id[q].gold_docs_final_global) for q in used}
    groups = {}
    for partition in ("train", "validation"):
        groups |= {q: f"{partition}:{min(g)}" for g in split.groups[partition] for q in g}
    note(f"fit={len(fit_ids)} internal_dev={len(dev_ids)} validation={len(validation_ids)}")

    started = time.perf_counter()
    kiwi = TokenizedBM25(documents, KiwiTokenizer())
    lexical = {}
    for q in used:
        scores = kiwi.scores(by_id[q].query_ko)
        order = np.lexsort((doc_ids, -scores))[: config.candidate_depth]
        lexical[q] = [Hit(int(doc_ids[i]), float(scores[i])) for i in order]
    note(f"Kiwi BM25 candidates in {time.perf_counter() - started:.1f}s")

    encoder = PortableE5(device=config.device, seed=config.seed)
    timings: dict[str, float] = {}

    def encode_state(tag: str) -> tuple[np.ndarray, dict[int, list[Hit]]]:
        started = time.perf_counter()
        corpus = encoder.encode(
            corpus_texts,
            kind="passage",
            max_length=config.passage_inference_max_length,
            batch_size=config.inference_batch_size,
        )
        queries = dev_ids + validation_ids
        vectors = encoder.encode(
            [by_id[q].query_ko for q in queries],
            kind="query",
            max_length=config.query_max_length,
            batch_size=config.inference_batch_size,
        )
        ranked = dense_rankings(vectors, corpus, doc_ids, config.candidate_depth)
        hits = dict(zip(queries, ranked, strict=True))
        timings[f"encode_{tag}_seconds"] = time.perf_counter() - started
        note(f"{tag}: encoded corpus+queries in {timings[f'encode_{tag}_seconds']:.1f}s")
        return corpus, hits

    def dev_score(hits: Mapping[int, list[Hit]]) -> float:
        return float(
            np.mean([ndcg_at_k([h.doc_id for h in hits[q]], relevant[q], 10) for q in dev_ids])
        )

    _, zero_shot = encode_state("zero_shot")
    parity = float(
        np.mean(
            [
                ndcg_at_k([h.doc_id for h in zero_shot[q][:100]], relevant[q], 10)
                for q in validation100
            ]
        )
    )
    note(
        f"zero-shot validation100 dense nDCG@10 {parity:.6f} "
        f"(M2 CUDA {M2_VALIDATION100_DENSE_NDCG})"
    )
    epochs = [{"epoch": 0, "internal_dev_dense_ndcg_at_10": dev_score(zero_shot)}]
    note(f"epoch 0 internal-dev dense nDCG@10 {epochs[0]['internal_dev_dense_ndcg_at_10']:.4f}")

    siblings = {q: [d.global_doc_id for d in by_id[q].docs_ko] for q in fit_ids}
    fit_queries = {q: by_id[q].query_ko for q in fit_ids}
    fit_rankings = {q: [h.doc_id for h in lexical[q]] for q in fit_ids}
    steps_per_epoch = math.ceil(
        len(build_examples(fit_queries, relevant, siblings, fit_rankings, train_key, config, 1))
        / config.batch_size
    )
    if args.smoke:
        steps_per_epoch = 3
    total_steps = steps_per_epoch * config.max_epochs
    optimizer = torch.optim.AdamW(
        encoder.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(config.warmup_fraction * total_steps), total_steps
    )

    def step(loss) -> None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        encoder.release_cache()

    def embed(texts: list[str], kind: str):
        limit = config.query_max_length if kind == "query" else config.passage_train_max_length
        chunk = TRAIN_FORWARD_CHUNK if kind == "passage" else 0
        return encoder.embed(
            texts, kind=kind, max_length=limit, chunk_size=chunk, pad_multiple=TRAIN_PAD_MULTIPLE
        )

    def progress(done: int, loss: float) -> None:
        if done % 20 == 0:
            note(f"  step {done}/{steps_per_epoch} loss {loss:.4f}")

    encoder.enable_gradient_checkpointing()
    states = {0: zero_shot}
    checkpoints = {}
    last_epoch = config.stop_after_epoch or config.max_epochs
    for epoch in range(1, last_epoch + 1):
        examples = build_examples(
            fit_queries, relevant, siblings, fit_rankings, train_key, config, epoch
        )
        batches = make_batches(examples, config.batch_size, config.seed, epoch)[:steps_per_epoch]
        encoder.model.train()
        started = time.perf_counter()
        losses = train_epoch(
            batches,
            embed,
            passage_text,
            relevant,
            train_key,
            step,
            config.temperature,
            progress,
            excluded_by_query=siblings if config.exclude_record_siblings else None,
        )
        encoder.release_cache()
        timings[f"train_epoch_{epoch}_seconds"] = time.perf_counter() - started
        note(
            f"epoch {epoch}: {len(batches)} steps, {len(examples)} examples, "
            f"mean loss {np.mean(losses):.4f}, {timings[f'train_epoch_{epoch}_seconds']:.1f}s"
        )
        checkpoints[epoch] = encoder.save(args.output_dir / f"checkpoint_epoch{epoch}")
        _, states[epoch] = encode_state(f"epoch{epoch}")
        dev = dev_score(states[epoch])
        epochs.append(
            {
                "epoch": epoch,
                "steps": len(batches),
                "examples": len(examples),
                "mean_loss": float(np.mean(losses)),
                "first_loss": losses[0],
                "last_loss": losses[-1],
                "checkpoint_sha256": checkpoints[epoch],
                "internal_dev_dense_ndcg_at_10": dev,
            }
        )
        note(f"epoch {epoch} internal-dev dense nDCG@10 {dev:.4f}")

    trained = [e for e in epochs if e["epoch"] > 0]
    selected = max(trained, key=lambda e: (e["internal_dev_dense_ndcg_at_10"], -e["epoch"]))
    note(f"selected epoch {selected['epoch']} by internal-dev only")

    arms: dict[str, dict[int, list[int]]] = {}
    for name, hits in (("e5_zero_shot", zero_shot), ("e5_ft", states[selected["epoch"]])):
        arms[f"{name}_dense"] = {q: [h.doc_id for h in hits[q]] for q in hits}
        arms[f"{name}_hybrid"] = {q: fuse(lexical[q], hits[q], config) for q in hits}
    arms["kiwi_bm25"] = {q: [h.doc_id for h in lexical[q]] for q in dev_ids + validation_ids}

    results = {}
    for partition, ids in (("internal_dev", dev_ids), ("validation", validation_ids)):
        rows = score_arms(ids, relevant, arms)
        labels = [groups[q] for q in ids]
        results[partition] = {
            "query_count": len(ids),
            "group_count": len(set(labels)),
            "means": {
                arm: {m: float(np.mean([r[arm][m] for r in rows])) for m in rows[0][arm]}
                for arm in arms
            },
            "primary": contrast(rows, labels, *PRIMARY, config.seed),
            "secondary": {
                f"{a}_vs_{b}": contrast(rows, labels, a, b, config.seed) for a, b in SECONDARY
            },
        }
        with (args.output_dir / f"{partition}_per_query.jsonl").open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
    with (args.output_dir / "candidates_e5_ft_hybrid.jsonl").open("x") as stream:
        for q, ranking in arms["e5_ft_hybrid"].items():
            stream.write(json.dumps({"query_id": q, "ranking": ranking}) + "\n")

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
        "source_snapshot_sha256": source["source_snapshot_sha256"],
        "git_commit": source["git_commit"],
        "git_dirty": source["git_dirty"],
        "torch": torch.__version__,
        "device": config.device,
        "base_weights_sha256": encoder.weights_sha256,
        "lexical_arm": TOKENIZER_VERSION,
        "fit_query_count": len(fit_ids),
        "internal_dev_query_count": len(dev_ids),
        "epoch_selection": "max internal-dev dense nDCG@10 over trained epochs; ties earlier",
        "epochs": epochs,
        "selected_epoch": selected["epoch"],
        "selected_checkpoint_sha256": selected["checkpoint_sha256"],
        "zero_shot_validation100_dense_ndcg_at_10": parity,
        "m2_cuda_validation100_dense_ndcg_at_10": M2_VALIDATION100_DENSE_NDCG,
        "training_truncated_inputs_cumulative": encoder.truncated_inputs,
        "gradient_checkpointing": True,
        "train_passage_forward_chunk": TRAIN_FORWARD_CHUNK,
        "train_pad_multiple": TRAIN_PAD_MULTIPLE,
        "mps_cache_release": "after every optimizer step and every encoding pass",
        "timings": timings,
        "timing_scope": "single process on the explicitly recorded device; not a service benchmark",
        "test_partition_analyzed": False,
        "primary_contrast": f"{PRIMARY[0]} minus {PRIMARY[1]} on validation",
        "results": results,
    }
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    note(json.dumps(results["validation"]["primary"]["ndcg_at_10"]))
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
