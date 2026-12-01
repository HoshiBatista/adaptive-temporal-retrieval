"""VCE: specialize the R3 cross-encoder on version-only groups with date counterfactuals.

Starts from the frozen R3 checkpoint. Training groups come from fit-query record pools:
the positive, real near-duplicate siblings and date/duration counterfactuals of the
positive (see `training.version_groups`). Internal dev is scored after training in two
ways: record-pool version selection (R1/R3-comparable) and VAR-CE reranking of the frozen
R2b candidates for the configured alphas. Validation and test are not used here.
"""

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, verify_split
from temporalproof.data.timelyqa import DatasetError
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.error_decomposition import char_trigrams
from temporalproof.evaluation.metrics import ndcg_at_k
from temporalproof.evaluation.rerank_finetune import pool_ndcg
from temporalproof.evaluation.var_ce import families_to_score, family_rerank, fused_scores
from temporalproof.retrieval.portable_device import device_profile
from temporalproof.retrieval.version_families import families_from_pairs, pair_similarities
from temporalproof.training.contrastive import internal_dev_groups, make_batches
from temporalproof.training.listwise import train_epoch
from temporalproof.training.version_groups import version_groups

STAGE = "VCE"


class VersionCeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    device: str
    epochs: int = Field(ge=1)
    batch_groups: int = Field(ge=1)
    group_width: int = Field(ge=2)
    max_siblings: int = Field(ge=0)
    tau: float = Field(gt=0, le=1)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_fraction: float = Field(ge=0, lt=1)
    pair_max_length: int = Field(ge=16, le=512)
    inference_batch_size: int = Field(ge=1)
    internal_dev_modulus: int = Field(ge=2)
    train_forward_chunk: int = Field(ge=0)
    train_pad_multiple: int = Field(ge=1)
    r2b_run: str
    r3_run: str
    var_ce_alphas: tuple[float, ...]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--smoke", action="store_true", help="3 steps, 10 dev queries")
    parser.add_argument(
        "--device", choices=("mps", "cpu", "cuda"), help="smoke-only device override"
    )
    args = parser.parse_args(argv)
    config = VersionCeConfig.model_validate_json(args.config.read_text())
    if args.device and not args.smoke:
        parser.error("--device overrides are for smoke runs")
    if args.device:
        config = config.model_copy(update={"device": args.device})

    r3 = json.loads((Path(config.r3_run) / "summary.json").read_text())
    if r3.get("smoke"):
        raise DatasetError("VCE starts from a completed non-smoke R3 run")
    epoch = r3["selected_epoch"]
    start_sha = next(e["checkpoint_sha256"] for e in r3["epochs"] if e["epoch"] == epoch)
    candidates_path = Path(config.r2b_run) / "candidates_e5_ft_hybrid.jsonl"
    if r3["first_stage"]["candidates_sha256"] != sha256_file(candidates_path):
        raise DatasetError("R3 and R2b candidates disagree")
    candidates = {
        int(r["query_id"]): [int(d) for d in r["ranking"]]
        for r in map(json.loads, candidates_path.read_text().splitlines())
    }
    split = SplitManifest.model_validate_json(args.split.read_text())
    records = load_archive_records(args.archive)
    verify_split(split, records, ARCHIVE_SHA256)
    by_id = {r.index: r for r in records}
    dev = internal_dev_groups(split.groups["train"], config.seed, config.internal_dev_modulus)
    fit_ids = [q for q in split.query_ids("train") if q not in dev]
    dev_ids = sorted(q for q in split.query_ids("train") if q in dev)
    if args.smoke:
        dev_ids = dev_ids[:10]
    texts = {d.global_doc_id: d.text for r in records for d in r.docs_ko}

    synthetic: dict[int, str] = {}
    examples = []
    for q in fit_ids:
        record = by_id[q]
        examples += version_groups(
            q,
            record.query_ko,
            [d.global_doc_id for d in record.docs_ko],
            set(record.gold_docs_final_global),
            texts,
            tau=config.tau,
            width=config.group_width,
            max_siblings=config.max_siblings,
            seed=config.seed,
            synthetic=synthetic,
        )
    passage_text = texts | synthetic
    real_siblings = [sum(n > 0 for n in e.negatives) for e in examples]

    args.output_dir.mkdir(parents=True, exist_ok=False)
    log = (args.output_dir / "log.txt").open("x", encoding="utf-8")

    def note(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    note(f"{len(examples)} version groups, mean real siblings {np.mean(real_siblings):.2f}")

    import torch
    from transformers import get_linear_schedule_with_warmup

    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    model = PortableCrossEncoder(
        Path(config.r3_run) / f"checkpoint_epoch{epoch}", device=config.device, seed=config.seed
    )
    if model.weights_sha256 != start_sha:
        raise DatasetError("R3 starting checkpoint checksum mismatch")

    def evaluate(tag: str) -> dict:
        pools, var = [], {a: [] for a in config.var_ce_alphas}
        fast = []
        for q in dev_ids:
            record = by_id[q]
            gold = set(record.gold_docs_final_global)
            local = [d.global_doc_id for d in record.docs_ko]
            values, _ = model.score(
                record.query_ko,
                [texts[d] for d in local],
                max_length=config.pair_max_length,
                batch_size=config.inference_batch_size,
            )
            pools.append(pool_ndcg(record, values.tolist()))
            ranking = candidates[q][:100]
            labels = families_from_pairs(
                len(ranking),
                pair_similarities([char_trigrams(texts[d]) for d in ranking]),
                config.tau,
            )
            selected = families_to_score(labels, 10, 2)
            members = [d for d, lab in zip(ranking, labels, strict=True) if lab in selected]
            scores, _ = model.score(
                record.query_ko,
                [texts[d] for d in members],
                max_length=config.pair_max_length,
                batch_size=config.inference_batch_size,
            )
            ce = dict(zip(members, scores.tolist(), strict=True))
            fast.append(ndcg_at_k(candidates[q], gold, 10))
            for alpha in config.var_ce_alphas:
                reranked = (
                    family_rerank(
                        ranking, labels, selected, fused_scores(ranking, labels, ce, alpha)
                    )
                    + candidates[q][100:]
                )
                var[alpha].append(ndcg_at_k(reranked, gold, 10))
        model.release_cache()
        result = {
            "pool_ndcg_at_10": float(np.mean([p["pool_ndcg_at_10"] for p in pools])),
            "pool_success_at_1": float(np.mean([p["pool_success_at_1"] for p in pools])),
            "fast_ndcg_at_10": float(np.mean(fast)),
            **{f"var_ce_a{a}_ndcg_at_10": float(np.mean(v)) for a, v in var.items()},
        }
        note(f"{tag}: {json.dumps(result)}")
        return result

    before = evaluate("R3 start (internal dev)")
    steps = math.ceil(len(examples) / config.batch_groups) * config.epochs
    if args.smoke:
        steps = 3
    model.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(
        model.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(config.warmup_fraction * steps), steps
    )

    def step(loss) -> None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        model.release_cache()

    def logits(queries: list[str], passages: list[str]):
        return model.logits(
            queries,
            passages,
            max_length=config.pair_max_length,
            chunk_size=config.train_forward_chunk,
            pad_multiple=config.train_pad_multiple,
        )

    def progress(done: int, loss: float) -> None:
        if done % 20 == 0:
            note(f"  step {done} loss {loss:.4f}")

    losses = []
    started = time.perf_counter()
    for epoch_index in range(1, config.epochs + 1):
        batches = make_batches(examples, config.batch_groups, config.seed, epoch_index)
        remaining = steps - len(losses)
        model.model.train()
        losses += train_epoch(batches[:remaining], logits, passage_text, step, progress)
    train_seconds = time.perf_counter() - started
    checkpoint = model.save(args.output_dir / "checkpoint")
    after = evaluate("VCE (internal dev)")

    summary = {
        "stage": STAGE,
        "device_profile": device_profile(torch, config.device),
        "smoke": args.smoke,
        "config": config.model_dump(),
        "config_file_sha256": sha256_file(args.config),
        "archive_sha256": ARCHIVE_SHA256,
        "start_checkpoint_sha256": start_sha,
        "checkpoint_sha256": checkpoint,
        "groups": len(examples),
        "mean_real_siblings": float(np.mean(real_siblings)),
        "synthetic_counterfactuals": len(synthetic),
        "steps": len(losses),
        "mean_loss": float(np.mean(losses)),
        "train_seconds": train_seconds,
        "internal_dev_queries": len(dev_ids),
        "internal_dev_before": before,
        "internal_dev_after": after,
        "validation_or_test_used": False,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
    }
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
