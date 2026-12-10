"""Six preregistered matched-update CE trajectories plus frozen router diagnostics."""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import run_nc8_ce_size as old
from nc9_analysis import (
    contrast,
    repeat_stability,
    router_decisions,
    router_partition,
    score_router,
)

from temporalproof.evaluation import nested_fold as nf
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.selective_latency import selective_fusion

ROOT = Path("artifacts/nc9_matched_steps_v1")
PLAN = Path("configs/experiments/nc9_matched_steps_v1.json")
PROTOCOL = Path("docs/nc9_protocol.md")
EXPORT = Path("experiments/results/nc9_matched_steps_v1.json")
LIMIT = 7200


def make_plan():
    reference = old.reference()
    previous = json.loads(old.PLAN.read_text())
    split = nf.SplitManifest.model_validate_json(nf.DEFAULT_SPLIT.read_text())
    if old.make_plan(reference, split) != previous:
        raise ValueError("original plan drift")
    group = json.loads(Path("configs/splits/router_nested_train_v1.json").read_text())["group_of"]
    ids = reference["fold"]["score_ids"]
    train, score = router_partition(ids, group)
    jobs = {}
    for seed in (1729, 1730, 1731):
        for size, fit in (
            (400, previous["jobs"]["subset1729_n400"]["fit_ids"]),
            (1241, reference["fold"]["fit_ids"]),
        ):
            jobs[f"n{size}_seed{seed}"] = {"seed": seed, "fit_ids": fit, "size": size}
    return {
        "jobs": jobs,
        "checkpoints": [126, 388],
        "scheduler_steps": 388,
        "warmup_steps": 38,
        "score_ids": ids,
        "router_train_ids": train,
        "router_score_ids": score,
        "group_of": {str(q): group[str(q)] for q in ids},
        "config_sha256": nf.sha256_file(old.CONFIG),
        "previous_plan_sha256": nf.sha256_file(old.PLAN),
        "archive_sha256": nf.ARCHIVE_SHA256,
        "reference_summary_sha256": nf.sha256_file(old.REFERENCE / "summary.json"),
        "split_sha256": nf.sha256_file(nf.DEFAULT_SPLIT),
    }


def snapshot(model, name, step, plan, spec, records, texts, stats, config):
    """Preserve training RNG across deterministic scoring of an intermediate state."""
    torch = model.torch
    rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all(),
    )
    out = ROOT / name / f"step{step}"
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = model.save(out / "checkpoint")
    reference_rows = nf.read_rows(old.REFERENCE / "predictions.jsonl")
    if [r["query_id"] for r in reference_rows] != plan["score_ids"]:
        raise ValueError("score coverage drift")
    with (out / "predictions.jsonl").open("x") as stream:
        for r in reference_rows:
            q, fast = r["query_id"], r["rankings"]["fast"]
            logits, _ = model.score(
                records[q].query_ko,
                [texts[d] for d in fast[:100]],
                max_length=config.pair_max_length,
                batch_size=config.inference_batch_size,
            )
            ranking = selective_fusion(fast, dict(zip(fast[:100], logits, strict=True)), 100)
            stream.write(
                json.dumps({"query_id": q, "ranking": ranking, "logits": logits.tolist()}) + "\n"
            )
    outcomes = []
    for r in nf.read_rows(out / "predictions.jsonl"):
        gold = set(records[r["query_id"]].gold_docs_final_global)
        outcomes.append(
            {
                "query_id": r["query_id"],
                "ndcg_at_10": ndcg_at_k(r["ranking"], gold, 10),
                "recall_at_10": recall_at_k(r["ranking"], gold, 10),
                "recall_at_100": recall_at_k(r["ranking"], gold, 100),
            }
        )
    nf.write_rows(out / "outcomes.jsonl", outcomes)
    write_new(
        out / "summary.json",
        {
            "spec": spec,
            "optimizer_steps": step,
            "scheduler_steps": plan["scheduler_steps"],
            "warmup_steps": plan["warmup_steps"],
            "exposure": stats,
            "checkpoint_sha256": checkpoint,
            "predictions_sha256": nf.sha256_file(out / "predictions.jsonl"),
            "outcomes_sha256": nf.sha256_file(out / "outcomes.jsonl"),
            "hardware": nf.device_profile(torch, "cuda"),
            "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        },
    )
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    torch.set_rng_state(rng[2])
    torch.cuda.set_rng_state_all(rng[3])


def job(name):
    import torch
    from transformers import get_linear_schedule_with_warmup

    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    plan = json.loads(PLAN.read_text())
    spec = plan["jobs"][name]
    old.reference()
    if nf.sha256_file(nf.DEFAULT_ARCHIVE) != plan["archive_sha256"]:
        raise ValueError("archive drift")
    records = {r.index: r for r in nf.load_archive_records(nf.DEFAULT_ARCHIVE)}
    fit = spec["fit_ids"]
    if set(fit) & set(plan["score_ids"]):
        raise ValueError("score query in fit")
    texts = {d.global_doc_id: d.text for r in records.values() for d in r.docs_ko}
    keys = {d: nf.normalize(t) for d, t in texts.items()}
    lexical_path = Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl")
    if nf.sha256_file(lexical_path) != old.reference()["lexical_sha256"]:
        raise ValueError("lexical drift")
    lexical = {
        r["query_id"]: [nf.Hit(d, s) for d, s in r["hits"]] for r in nf.read_rows(lexical_path)
    }
    config = nf.RerankConfig.model_validate_json(old.CONFIG.read_text()).model_copy(
        update={"seed": spec["seed"]}
    )
    mining = nf.FinetuneConfig(
        seed=config.seed,
        sibling_negatives=config.sibling_negatives,
        rank_negatives=config.rank_negatives,
        negative_max_rank=config.negative_max_rank,
    )
    model = PortableCrossEncoder(device="cuda", seed=config.seed)
    model.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(
        model.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, plan["warmup_steps"], plan["scheduler_steps"]
    )
    step_count, consumed = 0, 0
    seen = set()
    trace = []
    seconds = 0.0
    epoch = 0

    def update(loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        model.release_cache()

    def logits(queries, passages):
        return model.logits(
            queries,
            passages,
            max_length=config.pair_max_length,
            chunk_size=config.train_forward_chunk,
            pad_multiple=config.train_pad_multiple,
        )

    while step_count < max(plan["checkpoints"]):
        epoch += 1
        examples, _ = nf.training_examples(records, fit, lexical, keys, mining, epoch)
        retained = nf.full_width(examples)
        if len(retained) != len(examples) or not retained:
            raise ValueError("missing training groups")
        batches = nf.make_batches(retained, config.batch_groups, config.seed, epoch)
        for batch in batches:
            model.model.train()
            started = time.perf_counter()
            loss = nf.ce_train_epoch([batch], logits, texts, update)[0]
            seconds += time.perf_counter() - started
            step_count += 1
            consumed += len(batch)
            seen.update(e.query_id for e in batch)
            trace.append(
                {
                    "step": step_count,
                    "epoch": epoch,
                    "loss": loss,
                    "examples": len(batch),
                    "lr_after_step": scheduler.get_last_lr()[0],
                }
            )
            if step_count % 40 == 0:
                print(f"{name} step{step_count}/388 epoch{epoch} loss={loss:.4f}", flush=True)
            if step_count in plan["checkpoints"]:
                stats = {
                    "examples_consumed": consumed,
                    "unique_queries_consumed": len(seen),
                    "training_seconds": seconds,
                    "epoch_at_checkpoint": epoch,
                    "loss_mean": float(np.mean([r["loss"] for r in trace])),
                }
                snapshot(model, name, step_count, plan, spec, records, texts, stats, config)
                print(f"{name} checkpoint{step_count} saved and scored", flush=True)
            if step_count == max(plan["checkpoints"]):
                break
    nf.write_rows(ROOT / name / "training_trace.jsonl", trace)


def verify_checkpoint(name, step, source):
    path = ROOT / name / f"step{step}"
    summary = json.loads((path / "summary.json").read_text())
    for file, key in (
        ("checkpoint/model.safetensors", "checkpoint_sha256"),
        ("predictions.jsonl", "predictions_sha256"),
        ("outcomes.jsonl", "outcomes_sha256"),
    ):
        if nf.sha256_file(path / file) != summary[key]:
            raise ValueError("checkpoint artifact drift")
    if summary["source_snapshot_sha256"] != source["source_snapshot_sha256"]:
        raise ValueError("checkpoint source drift")
    if summary["optimizer_steps"] != step or summary["hardware"]["device"] != "cuda":
        raise ValueError("unexpected execution profile")
    rows = nf.read_rows(path / "outcomes.jsonl")
    return rows, summary


def aggregate(plan, source):
    ids = plan["score_ids"]
    groups = [str(plan["group_of"][str(q)]) for q in ids]
    values, summaries = {}, {}
    for name in plan["jobs"]:
        for step in plan["checkpoints"]:
            rows, summary = verify_checkpoint(name, step, source)
            if [r["query_id"] for r in rows] != ids:
                raise ValueError("outcome coverage mismatch")
            values[name, step] = np.array([r["ndcg_at_10"] for r in rows])
            summaries[f"{name}_step{step}"] = {
                "ndcg_at_10": float(values[name, step].mean()),
                "summary_sha256": nf.sha256_file(ROOT / name / f"step{step}" / "summary.json"),
                "exposure": summary["exposure"],
            }
    contrasts = {}
    for seed in (1729, 1730, 1731):
        for step in plan["checkpoints"]:
            contrasts[f"full_minus400_seed{seed}_step{step}"] = contrast(
                values[f"n1241_seed{seed}", step], values[f"n400_seed{seed}", step], groups, 12
            )
        for size in (400, 1241):
            name = f"n{size}_seed{seed}"
            contrasts[f"high_minus_low_{name}"] = contrast(
                values[name, 388], values[name, 126], groups, 12
            )
    reference_rows = nf.read_rows(old.REFERENCE / "outcomes.jsonl")
    fast = {r["query_id"]: r["quality"]["fast"]["ndcg_at_10"] for r in reference_rows}
    gains = {
        q: [float(values[f"n1241_seed{s}", 388][i] - fast[q]) for s in (1729, 1730, 1731)]
        for i, q in enumerate(ids)
    }
    features = {
        r["query_id"]: r["features"] for r in nf.read_rows(old.REFERENCE / "predictions.jsonl")
    }
    train_ids, test_ids = plan["router_train_ids"], plan["router_score_ids"]
    policies = router_decisions(features, ids, train_ids, test_ids, [gains[q] for q in train_ids])
    write_new(ROOT / "router_decisions.json", {"score_ids": test_ids, "policies": policies})
    routing = score_router(
        policies,
        [fast[q] for q in test_ids],
        [gains[q] for q in test_ids],
        [str(plan["group_of"][str(q)]) for q in test_ids],
    )
    routing.update(
        train_queries=len(train_ids),
        score_queries=len(test_ids),
        decisions_sha256=nf.sha256_file(ROOT / "router_decisions.json"),
    )
    routing["repeated_target_stability"] = repeat_stability([gains[q] for q in ids])
    write_new(
        EXPORT,
        {
            "stage": "NC9_MATCHED_STEPS_AND_ROUTER_DIAGNOSTICS",
            "source_commit": source["git_commit"],
            "source_snapshot_sha256": source["source_snapshot_sha256"],
            "protocol_sha256": nf.sha256_file(PROTOCOL),
            "plan_sha256": nf.sha256_file(PLAN),
            "queries": len(ids),
            "groups": len(set(groups)),
            "checkpoints": summaries,
            "primary_size_step_contrasts": contrasts,
            "router_diagnostic": routing,
            "scope": "conditional previously observed development queries; no new final inference",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--job")
    args = parser.parse_args()
    if args.job:
        job(args.job)
        return
    plan = make_plan()
    if args.prepare:
        write_new(PLAN, plan)
        return
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        parser.error("commit source/protocol/plan before launch")
    if json.loads(PLAN.read_text()) != plan:
        raise ValueError("frozen plan drift")
    files = [
        Path(__file__),
        Path("experiments/nc9_analysis.py"),
        PROTOCOL,
        PLAN,
        Path(old.__file__),
        Path("experiments/nc8_saved_diagnostics.py"),
        old.PLAN,
        old.CONFIG,
        nf.DEFAULT_SPLIT,
    ]
    hashes = {str(p): nf.sha256_file(p) for p in files}
    ROOT.mkdir(parents=True, exist_ok=False)
    write_new(ROOT / "frozen_inputs.json", {"hashes": hashes, "source": source})
    started = time.monotonic()
    state = {"state": "preparing", "jobs": [], "started_utc": datetime.now(UTC).isoformat()}

    def save():
        state.update(
            updated_utc=datetime.now(UTC).isoformat(), elapsed_seconds=time.monotonic() - started
        )
        temp = ROOT / "status.tmp"
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(ROOT / "status.json")

    def unchanged():
        if (
            any(nf.sha256_file(Path(p)) != h for p, h in hashes.items())
            or source_snapshot(Path.cwd())["source_snapshot_sha256"]
            != source["source_snapshot_sha256"]
        ):
            raise ValueError("frozen input drift")

    save()
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    try:
        for name in plan["jobs"]:
            unchanged()
            entry = {"name": name, "state": "running"}
            state["jobs"].append(entry)
            state.update(state="running", current_job=name)
            save()
            remaining = LIMIT - (time.monotonic() - started)
            if remaining <= 0:
                raise subprocess.TimeoutExpired("NC9 session", LIMIT)
            with (ROOT / f"{name}.log").open("x") as log:
                result = subprocess.run(
                    [sys.executable, "-u", str(Path(__file__)), "--job", name],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=remaining,
                )
            entry.update(
                state="finished" if not result.returncode else "failed",
                returncode=result.returncode,
            )
            save()
            if result.returncode:
                raise RuntimeError("NC9 trajectory failed")
        unchanged()
        old.reference()
        aggregate(plan, source)
        state["state"] = "finished"
        save()
    except BaseException as e:
        state.update(
            state="budget_exhausted" if isinstance(e, subprocess.TimeoutExpired) else "failed",
            error=str(e),
        )
        save()
        raise


if __name__ == "__main__":
    main()
