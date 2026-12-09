"""Frozen-epoch R2b/R3 fits for strictly separated router inner/outer folds."""

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, normalize, verify_split
from temporalproof.evaluation.baseline import _write_json, source_snapshot
from temporalproof.evaluation.dense_finetune import dense_rankings, metrics
from temporalproof.evaluation.error_decomposition import char_trigrams
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.evaluation.var_ce import families_to_score, family_rerank, fused_scores
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.korean_bm25 import TOKENIZER_VERSION, KiwiTokenizer, TokenizedBM25
from temporalproof.retrieval.portable_device import device_profile
from temporalproof.retrieval.version_families import families_from_pairs, pair_similarities
from temporalproof.routing.adaptive import feature_row, version_features
from temporalproof.routing.features import extract_features
from temporalproof.routing.utility import predeep_decisions, serial_decisions
from temporalproof.training.contrastive import (
    FinetuneConfig,
    build_examples,
    make_batches,
    train_epoch,
)
from temporalproof.training.listwise import RerankConfig, full_width, rerank
from temporalproof.training.listwise import train_epoch as ce_train_epoch
from temporalproof.training.nested_plan import NestedConfig, ids_digest, load_plan, restricted_gold


def training_examples(by_id, fit_ids, lexical, text_key, config, epoch):
    queries = {q: by_id[q].query_ko for q in fit_ids}
    gold = restricted_gold(by_id, fit_ids)
    siblings = {q: [d.global_doc_id for d in by_id[q].docs_ko] for q in fit_ids}
    ranks = {q: [h.doc_id for h in lexical[q]] for q in fit_ids}
    examples = build_examples(queries, gold, siblings, ranks, text_key, config, epoch)
    if any(e.query_id not in set(fit_ids) for e in examples):
        raise ValueError("example escaped fit boundary")
    return examples, gold


def fit_model(model, by_id, fit_ids, lexical, texts, text_key, config, *, cross_encoder, note):
    import torch
    from transformers import get_linear_schedule_with_warmup

    mining = (
        FinetuneConfig(
            seed=config.seed,
            sibling_negatives=config.sibling_negatives,
            rank_negatives=config.rank_negatives,
            negative_max_rank=config.negative_max_rank,
        )
        if cross_encoder
        else config
    )

    def examples_for(epoch):
        examples, gold = training_examples(by_id, fit_ids, lexical, text_key, mining, epoch)
        retained = full_width(examples) if cross_encoder else examples
        return retained, gold, len(examples) - len(retained)

    initial, _, _ = examples_for(1)
    batch_size = config.batch_groups if cross_encoder else config.batch_size
    steps = math.ceil(len(initial) / batch_size)
    if not steps:
        raise ValueError("no training examples")
    total = steps * config.max_epochs
    optimizer = torch.optim.AdamW(
        model.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(config.warmup_fraction * total), total
    )
    model.enable_gradient_checkpointing()

    def step(loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        model.release_cache()

    def embed(batch, kind):
        return model.embed(
            batch,
            kind=kind,
            max_length=config.query_max_length
            if kind == "query"
            else config.passage_train_max_length,
            chunk_size=64 if kind == "passage" else 0,
            pad_multiple=32,
        )

    def logits(queries, passages):
        return model.logits(
            queries,
            passages,
            max_length=config.pair_max_length,
            chunk_size=config.train_forward_chunk,
            pad_multiple=config.train_pad_multiple,
        )

    epochs = []
    for epoch in range(1, config.max_epochs + 1):
        examples, gold, dropped = examples_for(epoch)
        batches = make_batches(examples, batch_size, config.seed, epoch)[:steps]
        model.model.train()
        started = time.perf_counter()

        def progress(done, loss, epoch=epoch):
            if done % 40 == 0:
                note(f"epoch{epoch} step{done}/{steps} loss={loss:.4f}")

        if cross_encoder:
            losses = ce_train_epoch(batches, logits, texts, step, progress)
        else:
            losses = train_epoch(
                batches, embed, texts, gold, text_key, step, config.temperature, progress
            )
        record = {
            "epoch": epoch,
            "steps": len(batches),
            "examples": len(examples),
            "dropped_short_pool": dropped,
            "loss_mean": float(np.mean(losses)),
            "seconds": time.perf_counter() - started,
        }
        epochs.append(record)
        note(json.dumps(record))
    optimizer.state.clear()
    return epochs


def deep_paths(model, query, fast, texts, config, r3, *, family_first):
    """Independent deep paths with alternating execution order and complete added-path timers."""
    head = fast[: config.family_depth]
    position = {d: i for i, d in enumerate(head)}
    result = {}
    order = ("family_fused", "global_fused") if family_first else ("global_fused", "family_fused")
    for arm in order:
        tick = time.perf_counter()
        if arm == "global_fused":
            members = head
            values, _ = model.score(
                query,
                [texts[d] for d in members],
                max_length=r3.pair_max_length,
                batch_size=r3.inference_batch_size,
            )
            ce = dict(zip(members, values.tolist(), strict=True))
            scores = fused_scores(head, [0] * len(head), ce, config.alpha)
            ranking = (
                sorted(head, key=lambda d: (-scores[d], position[d])) + fast[config.family_depth :]
            )
        else:
            labels = families_from_pairs(
                len(head), pair_similarities([char_trigrams(texts[d]) for d in head]), config.tau
            )
            selected = families_to_score(labels, config.touch_top, config.min_family_size)
            members = [d for d, lab in zip(head, labels, strict=True) if lab in selected]
            values, _ = model.score(
                query,
                [texts[d] for d in members],
                max_length=r3.pair_max_length,
                batch_size=r3.inference_batch_size,
            )
            ce = dict(zip(members, values.tolist(), strict=True))
            ranking = (
                family_rerank(head, labels, selected, fused_scores(head, labels, ce, config.alpha))
                + fast[config.family_depth :]
            )
        result[arm] = {
            "ranking": ranking,
            "logits": ce,
            "pairs": len(members),
            "seconds": time.perf_counter() - tick,
        }
    return result


def score_fold(
    model, ids, by_id, texts, fast, features, config, r3, output, router=None, budget_models=None
):
    """All route decisions and all rankings are persisted before held-fold metrics."""
    decisions = None
    if router is not None:
        decisions = predeep_decisions(router, [features[q] for q in ids], ids)
    write_rows(
        output / "predeep.jsonl",
        [
            {
                "query_id": q,
                "features": features[q],
                "decisions": serial_decisions(decisions, i) if decisions is not None else None,
            }
            for i, q in enumerate(ids)
        ],
    )
    if budget_models is not None:
        from temporalproof.routing.forest_budget import budget_decisions

        choices = budget_decisions(budget_models, [features[q] for q in ids])
        write_rows(
            output / "budget_decisions.jsonl",
            [
                {"query_id": q, "choices": {name: int(v[i]) for name, v in choices.items()}}
                for i, q in enumerate(ids)
            ],
        )
    predictions = []
    for index, q in enumerate(ids):
        paths = deep_paths(
            model, by_id[q].query_ko, fast[q], texts, config, r3, family_first=bool(index % 2)
        )
        head = fast[q][: config.family_depth]
        ce = paths["global_fused"]["logits"]
        predictions.append(
            {
                "query_id": q,
                "features": features[q],
                "rankings": {
                    "fast": fast[q],
                    "full_ce": rerank(fast[q], [ce[d] for d in head], len(head)),
                    "global_fused": paths["global_fused"]["ranking"],
                    "family_fused": paths["family_fused"]["ranking"],
                },
                "ce_logits": ce,
                "family_logits": paths["family_fused"]["logits"],
                "cost_seconds": {arm: paths[arm]["seconds"] for arm in paths},
                "pairs": {arm: paths[arm]["pairs"] for arm in paths},
                "decisions": serial_decisions(decisions, index) if decisions is not None else None,
            }
        )
        if (index + 1) % 100 == 0:
            print(f"scored {index + 1}/{len(ids)}", flush=True)
    write_rows(output / "predictions.jsonl", predictions)
    rows = []
    for pred in predictions:
        q = pred["query_id"]
        gold = set(by_id[q].gold_docs_final_global)
        rows.append(
            {
                "query_id": q,
                "features": features[q],
                "quality": {arm: metrics(rank, gold) for arm, rank in pred["rankings"].items()},
                "cost_seconds": pred["cost_seconds"],
                "pairs": pred["pairs"],
                "decisions": pred["decisions"],
            }
        )
    write_rows(output / "outcomes.jsonl", rows)
    return {
        "queries": len(ids),
        "means": {
            arm: {
                metric: float(np.mean([r["quality"][arm][metric] for r in rows]))
                for metric in rows[0]["quality"][arm]
            }
            for arm in rows[0]["quality"]
        },
        "timing_scope": "incremental deep paths including fusion/clustering; not complete request",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget-model", type=Path, help="frozen NC7 pre-deep budget model")
    args = parser.parse_args()
    config = NestedConfig.model_validate_json(args.config.read_text())
    plan = load_plan(config)
    budget_models = json.loads(args.budget_model.read_text()) if args.budget_model else None
    budget_model_sha = sha256_file(args.budget_model) if args.budget_model else None
    if budget_models is not None and (
        args.job != "outer"
        or budget_models["plan_sha256"] != config.plan_sha256
        or budget_models["outer_outcomes_read"]
    ):
        raise ValueError("budget policy is not frozen for this outer plan")
    if args.output_dir.exists():
        parser.error("output exists")
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    verify_split(split, records, ARCHIVE_SHA256)
    by_id = {r.index: r for r in records}
    documents = sorted((d for r in records for d in r.docs_ko), key=lambda d: d.global_doc_id)
    doc_ids = np.array([d.global_doc_id for d in documents], dtype=np.int64)
    texts = {d.global_doc_id: d.text for d in documents}
    text_key = {d: normalize(t) for d, t in texts.items()}
    r2 = FinetuneConfig.model_validate_json(Path(config.r2b_config).read_text())
    r3 = RerankConfig.model_validate_json(Path(config.r3_config).read_text())
    if (
        config.device != "cuda"
        or r2.device != "cuda"
        or r3.device != "cuda"
        or r2.max_epochs != 3
        or r3.max_epochs != 2
        or r2.seed != config.seed
        or r3.seed != config.seed
        or config.family_depth != r3.rerank_depth
    ):
        raise ValueError("requires frozen CUDA schedule3/2")
    args.output_dir.mkdir(parents=True)
    base = {
        "config": config.model_dump(),
        "config_sha256": sha256_file(args.config),
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "archive_sha256": ARCHIVE_SHA256,
        "plan_sha256": config.plan_sha256,
        "new_validation_transfer_test_inference": False,
        "tokenizer": TOKENIZER_VERSION,
    }
    _write_json(args.output_dir / "manifest.json", base)

    def note(message):
        print(f"[{time.strftime('%H:%M:%S')}] {args.job}: {message}", flush=True)

    if args.job == "prepare":
        started = time.perf_counter()
        index = TokenizedBM25(documents, KiwiTokenizer())
        rows = []
        for i, q in enumerate(plan["train_ids"]):
            scores = index.scores(by_id[q].query_ko)
            order = np.lexsort((doc_ids, -scores))[: r2.candidate_depth]
            rows.append(
                {"query_id": q, "hits": [[int(doc_ids[j]), float(scores[j])] for j in order]}
            )
            if (i + 1) % 500 == 0:
                note(f"lexical {i + 1}/{len(plan['train_ids'])}")
        write_rows(args.output_dir / "lexical.jsonl", rows)
        _write_json(
            args.output_dir / "summary.json",
            {
                **base,
                "stage": "NESTED_PREPARE",
                "queries": len(rows),
                "lexical_sha256": sha256_file(args.output_dir / "lexical.jsonl"),
                "seconds": time.perf_counter() - started,
                "labels_used": False,
            },
        )
        return
    fold = next((f for f in plan["folds"] if f["name"] == args.job), None)
    if fold is None:
        raise ValueError("unknown fold")
    prepared = Path(config.root) / "prepare"
    cache = json.loads((prepared / "summary.json").read_text())
    if (
        cache["plan_sha256"] != config.plan_sha256
        or sha256_file(prepared / "lexical.jsonl") != cache["lexical_sha256"]
    ):
        raise ValueError("lexical cache/plan changed")
    lexical = {
        r["query_id"]: [Hit(d, s) for d, s in r["hits"]]
        for r in read_rows(prepared / "lexical.jsonl")
    }
    if set(lexical) != set(plan["train_ids"]):
        raise ValueError("cache is not train-only and complete")
    fit_ids, ids = fold["fit_ids"], fold["score_ids"]
    _write_json(args.output_dir / "fold.json", fold)
    import torch

    from temporalproof.retrieval.portable_encoder import PortableE5
    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    encoder = PortableE5(device=config.device, seed=config.seed)
    e5_base_sha = encoder.weights_sha256
    note(f"R2b training fit={len(fit_ids)}, score={len(ids)}")
    e5_epochs = fit_model(
        encoder, by_id, fit_ids, lexical, texts, text_key, r2, cross_encoder=False, note=note
    )
    e5_sha = encoder.save(args.output_dir / "r2b_checkpoint")
    corpus = encoder.encode(
        [d.text for d in documents],
        kind="passage",
        max_length=r2.passage_inference_max_length,
        batch_size=r2.inference_batch_size,
    )
    vectors = encoder.encode(
        [by_id[q].query_ko for q in ids],
        kind="query",
        max_length=r2.query_max_length,
        batch_size=r2.inference_batch_size,
    )
    dense = dict(
        zip(ids, dense_rankings(vectors, corpus, doc_ids, r2.candidate_depth), strict=True)
    )
    del encoder, corpus, vectors
    gc.collect()
    torch.cuda.empty_cache()
    fused = {
        q: reciprocal_rank_fusion([lexical[q], dense[q]], r2.candidate_depth, r2.rrf_offset)
        for q in ids
    }
    fast = {q: [h.doc_id for h in fused[q]] for q in ids}
    doc_map = {d.global_doc_id: d for d in documents}
    features = {
        q: feature_row(
            extract_features(
                by_id[q].query_ko,
                by_id[q].query_insert_time,
                lexical[q][:100],
                dense[q][:100],
                fused[q][:100],
                doc_map,
            ),
            version_features(by_id[q].query_ko, [texts[d] for d in fast[q][:10]]),
        )
        for q in ids
    }
    model = PortableCrossEncoder(device=config.device, seed=config.seed)
    ce_base_sha = model.weights_sha256
    note("R3 training from pinned base, fixed final epoch2")
    ce_epochs = fit_model(
        model, by_id, fit_ids, lexical, texts, text_key, r3, cross_encoder=True, note=note
    )
    ce_sha = model.save(args.output_dir / "r3_checkpoint")
    router_path = Path(config.root) / "router_fit/router_model.json"
    router = (
        json.loads(router_path.read_text())
        if args.job == "outer" and not args.budget_model
        else None
    )
    if args.budget_model and sha256_file(args.budget_model) != budget_model_sha:
        raise ValueError("budget model changed during outer base fit")
    outcomes = score_fold(
        model,
        ids,
        by_id,
        texts,
        fast,
        features,
        config,
        r3,
        args.output_dir,
        router,
        budget_models=budget_models,
    )
    summary = {
        **base,
        "stage": "NESTED_FOLD",
        "fold": fold,
        "fit_ids_sha256": ids_digest(fit_ids),
        "score_ids_sha256": ids_digest(ids),
        "e5_base_sha256": e5_base_sha,
        "ce_base_sha256": ce_base_sha,
        "r2b_checkpoint_sha256": e5_sha,
        "r3_checkpoint_sha256": ce_sha,
        "r2b_epochs": e5_epochs,
        "r3_epochs": ce_epochs,
        "epoch_policy": "fixed final3/2; no score-fold selection",
        "lexical_sha256": cache["lexical_sha256"],
        "outcomes_sha256": sha256_file(args.output_dir / "outcomes.jsonl"),
        "predictions_sha256": sha256_file(args.output_dir / "predictions.jsonl"),
        "router_sha256": sha256_file(router_path) if router else None,
        **(
            {
                "budget_model_sha256": sha256_file(args.budget_model),
                "budget_decisions_sha256": sha256_file(args.output_dir / "budget_decisions.jsonl"),
            }
            if args.budget_model
            else {}
        ),
        "device_profile": device_profile(torch, config.device),
        **outcomes,
    }
    _write_json(args.output_dir / "summary.json", summary)
    note("fold completed")


if __name__ == "__main__":
    main()
