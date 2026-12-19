"""NC20–22 bounded encoder studies: separate seeds, matched negatives, base anchoring."""

import argparse
import gc
import json
import signal
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import run_nc17_precision as pilot
from nc20_training_data import (
    batch_schedule,
    digest_rows,
    examples,
    hard_match,
    mined_rows,
    selected_records,
)

from temporalproof.data.source import DEFAULT_ARCHIVE, MEMBER, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, normalize
from temporalproof.evaluation.dense_finetune import dense_rankings
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.encoder import DEFAULT_MODEL
from temporalproof.retrieval.fusion import reciprocal_rank_fusion

ROOT = Path("artifacts/nc20_encoder_v1")
PLAN = Path("configs/experiments/nc20_encoder_v1.json")
PROTOCOL = Path("docs/nc20_encoder_protocol.md")
JOBS = {
    "reference": {"optimizer_seed": 1729, "mining_seed": 1729, "support": "all", "anchor": 0},
    "optimizer1730": {"optimizer_seed": 1730, "mining_seed": 1729, "support": "all", "anchor": 0},
    "optimizer1731": {"optimizer_seed": 1731, "mining_seed": 1729, "support": "all", "anchor": 0},
    "mining1730": {"optimizer_seed": 1729, "mining_seed": 1730, "support": "all", "anchor": 0},
    "mining1731": {"optimizer_seed": 1729, "mining_seed": 1731, "support": "all", "anchor": 0},
    "matched_source": {
        "optimizer_seed": 1729,
        "mining_seed": 1729,
        "support": "matched_source",
        "anchor": 0,
    },
    "matched_other": {
        "optimizer_seed": 1729,
        "mining_seed": 1729,
        "support": "matched_other",
        "anchor": 0,
    },
    "anchored": {"optimizer_seed": 1729, "mining_seed": 1729, "support": "all", "anchor": 1},
}


def input_data(ids):
    with zipfile.ZipFile(DEFAULT_ARCHIVE) as archive, archive.open(MEMBER) as stream:
        records = selected_records(stream, set(ids))
    docs = pilot.documents()
    lexical = {
        r["query_id"]: [int(d) for d, _ in r["hits"]]
        for r in pilot.rows(Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl"))
    }
    return records, docs, lexical


def prepare():
    previous = pilot.read(Path("configs/experiments/nc18_router_v1.json"))
    pilot.check(previous)
    inner = pilot.read(Path("artifacts/router_nested_cuda_v1/inner0/fold.json"))
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    fit, score = sorted(inner["fit_ids"]), sorted(inner["score_ids"])
    groups = {q: str(min(g)) for g in split.groups["train"] for q in g}
    if (
        len(fit) != 1241
        or len(score) != 409
        or {groups[q] for q in fit} & {groups[q] for q in score}
    ):
        raise ValueError("requires fixed disjoint model-fit and development score groups")
    files = [
        Path("experiments/run_nc20_encoder.py"),
        Path("experiments/nc20_training_data.py"),
        PROTOCOL,
        DEFAULT_MODEL / "model.safetensors",
        DEFAULT_MODEL / "config.json",
    ]
    pilot.write_new(
        PLAN,
        {
            "fit_ids": fit,
            "score_ids": score,
            "group_of": {str(q): groups[q] for q in fit + score},
            "jobs": JOBS,
            "steps": 128,
            "batch_size": 32,
            "warmup_steps": 13,
            "query_tokens": 128,
            "passage_train_tokens": 256,
            "passage_inference_tokens": 512,
            "learning_rate": 2e-5,
            "weight_decay": 0.01,
            "temperature": 0.05,
            "hashes": previous["hashes"] | {str(p): sha256_file(p) for p in files},
            "source_snapshot_sha256": previous["source_snapshot_sha256"],
            "scope": (
                "Fixed short-budget official-train development; "
                "no epoch selection or fresh confirmation"
            ),
            "maximum_job_seconds": 1800,
            "reserved_outcomes_opened": False,
        },
    )


def encoder(weights=DEFAULT_MODEL, seed=1729):
    from temporalproof.retrieval.portable_encoder import PortableE5

    class BoundedE5(PortableE5):
        def embed(self, *args, **kwargs):
            result = super().embed(*args, **kwargs)
            if not self.model.training:
                self.torch.cuda.empty_cache()
            return result

    return BoundedE5(weights, device="cuda", seed=seed)


def corpus_encode(model, docs, length):
    texts = [docs[d].text for d in sorted(docs)]
    chunks = []
    for start in range(0, len(texts), 4096):
        chunks.append(
            model.encode(
                texts[start : start + 4096], kind="passage", max_length=length, batch_size=64
            )
        )
        print(
            json.dumps({"corpus_encoded": min(start + 4096, len(texts)), "tokens": length}),
            flush=True,
        )
    return np.concatenate(chunks)


def base_cache():
    plan = pilot.read(PLAN)
    pilot.check(plan)
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("committed clean source required")
    path = ROOT / "base"
    path.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    records, docs, lexical = input_data(plan["fit_ids"])
    keys = {d: normalize(doc.text) for d, doc in docs.items()}
    model = encoder()
    for length in (256, 512):
        np.save(path / f"corpus{length}.npy", corpus_encode(model, docs, length))
    qvectors = model.encode(
        [records[q]["query"] for q in plan["fit_ids"]], kind="query", max_length=128, batch_size=64
    )
    np.save(path / "fit_queries.npy", qvectors)
    _, score_queries = pilot.projected_inputs(set(plan["score_ids"]))
    np.save(
        path / "score_queries.npy",
        model.encode(
            [score_queries[q].strip() for q in plan["score_ids"]],
            kind="query",
            max_length=128,
            batch_size=64,
        ),
    )
    del model
    gc.collect()
    schedules = {}
    for seed in (1729, 1730, 1731):
        schedules[f"all{seed}"] = mined_rows(records, lexical, keys, seed)
    baseline = schedules["all1729"]
    common_source, common_other, pairs = [], [], []
    vectors = np.load(path / "corpus512.npy", mmap_mode="r")
    positions = {d: i for i, d in enumerate(sorted(docs))}
    lengths = {d: max(1, len(doc.text)) for d, doc in docs.items()}
    qpos = {q: i for i, q in enumerate(plan["fit_ids"])}
    reference = {r["query_id"]: r["negatives"] for r in baseline}
    common_ids = []
    for q in plan["fit_ids"]:
        r = records[q]
        forbidden = {keys[d] for d in r["gold"]}
        record_keys = {keys[d] for d in r["record"]}
        siblings = [d for d in reference[q][:2] if d in r["record"] and keys[d] not in forbidden]
        pool = [d for d in lexical[q][:300] if keys[d] not in forbidden | record_keys]
        if len(siblings) != 2 or not pool:
            continue
        needed = sorted(set(pool + siblings))
        similarities = vectors[[positions[d] for d in needed]] @ qvectors[qpos[q]]
        cosine = dict(zip(needed, map(float, similarities), strict=True))
        match = hard_match(siblings, pool, cosine, lengths, forbidden | record_keys, keys)
        if match is None:
            continue
        other, detail = match
        excluded = forbidden | record_keys | {keys[d] for d in other}
        shared = [d for d in pool if keys[d] not in excluded][:5]
        if len(shared) != 5:
            continue
        common_ids.append(q)
        pairs.extend([{**p, "query_id": q} for p in detail])
        for positive in r["gold"]:
            common_source.append(
                {"query_id": q, "positive": positive, "negatives": siblings + shared}
            )
            common_other.append({"query_id": q, "positive": positive, "negatives": other + shared})
    schedules["matched_source"], schedules["matched_other"] = common_source, common_other
    pilot.write_new(path / "schedules.json", schedules)
    pilot.write_new(path / "matching.json", {"queries": common_ids, "pairs": pairs})
    common_groups = {plan["group_of"][str(q)] for q in common_ids}
    pilot.write_new(
        path / "terminal.json",
        {
            "state": "finished",
            "plan_sha256": sha256_file(PLAN),
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "elapsed_seconds": time.monotonic() - started,
            "schedule_digests": {k: digest_rows(v) for k, v in schedules.items()},
            "common_queries": len(common_ids),
            "common_groups": len(common_groups),
            "matching_gate": len(common_groups) >= 200,
            "max_abs_cosine_difference": max(
                (abs(p["cosine_difference"]) for p in pairs), default=None
            ),
            "hashes": {p.name: sha256_file(p) for p in path.iterdir() if p.is_file()},
        },
    )
    print(
        json.dumps(
            {
                "base_ready": True,
                "matched_queries": len(common_ids),
                "matched_groups": len(common_groups),
            }
        ),
        flush=True,
    )


def check_base(plan):
    pilot.check(plan)
    terminal = pilot.read(ROOT / "base/terminal.json")
    if terminal["plan_sha256"] != sha256_file(PLAN):
        raise ValueError("base cache plan differs")
    for name, digest in terminal["hashes"].items():
        if sha256_file(ROOT / "base" / name) != digest:
            raise ValueError("base cache drift")
    return terminal


def job(name, resource=False):
    import torch
    from transformers import get_linear_schedule_with_warmup

    from temporalproof.retrieval.portable_device import device_profile
    from temporalproof.training.contrastive import batch_layout, info_nce

    plan = pilot.read(PLAN)
    terminal = check_base(plan)
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("committed clean source required")
    spec = plan["jobs"][name]
    if spec["support"].startswith("matched") and not terminal["matching_gate"]:
        raise ValueError("matching support gate failed before fitting")
    path = ROOT / ("resource" if resource else name)
    path.mkdir(exist_ok=False)
    started = time.monotonic()
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    records, docs, lexical = input_data(plan["fit_ids"])
    keys = {d: normalize(doc.text) for d, doc in docs.items()}
    schedules = pilot.read(ROOT / "base/schedules.json")
    schedule_key = f"all{spec['mining_seed']}" if spec["support"] == "all" else spec["support"]
    rows = schedules[schedule_key]
    indices = batch_schedule(rows, plan["steps"], plan["batch_size"])
    model = encoder(seed=spec["optimizer_seed"])
    model.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(
        model.model.parameters(), lr=plan["learning_rate"], weight_decay=plan["weight_decay"]
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, plan["warmup_steps"], plan["steps"])
    teacher_p = np.load(ROOT / "base/corpus256.npy", mmap_mode="r")
    teacher_q = np.load(ROOT / "base/fit_queries.npy", mmap_mode="r")
    dpos = {d: i for i, d in enumerate(sorted(docs))}
    qpos = {q: i for i, q in enumerate(plan["fit_ids"])}
    relevant = {q: set(r["gold"]) for q, r in records.items()}
    steps = 3 if resource else plan["steps"]
    trace = []

    def stop(signum, frame):
        raise InterruptedError("encoder study interrupted; no implicit retry")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for step in range(steps):
            if time.monotonic() - started > plan["maximum_job_seconds"]:
                raise TimeoutError("bounded encoder job exceeded cap")
            batch = examples(rows, records, indices[step])
            passages, positive_columns, mask = batch_layout(batch, relevant, keys)
            model.model.train()
            optimizer.zero_grad(set_to_none=True)
            qvec = model.embed(
                [e.query for e in batch],
                kind="query",
                max_length=128,
                chunk_size=16,
                pad_multiple=32,
            )
            pvec = model.embed(
                [docs[d].text for d in passages],
                kind="passage",
                max_length=256,
                chunk_size=32,
                pad_multiple=32,
            )
            retrieval_loss = info_nce(qvec, pvec, positive_columns, mask, plan["temperature"])
            anchor_loss = qvec.new_zeros(())
            if spec["anchor"]:
                tq = torch.as_tensor(
                    np.array(teacher_q[[qpos[e.query_id] for e in batch]]), device="cuda"
                )
                tp = torch.as_tensor(
                    np.array(teacher_p[[dpos[d] for d in passages]]), device="cuda"
                )
                anchor_loss = (
                    (1 - (qvec * tq).sum(1)).mean() + (1 - (pvec * tp).sum(1)).mean()
                ) / 2
            loss = retrieval_loss + spec["anchor"] * anchor_loss
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            scheduler.step()
            trace.append(
                {
                    "step": step + 1,
                    "retrieval_loss": float(retrieval_loss.detach().cpu()),
                    "anchor_loss": float(anchor_loss.detach().cpu()),
                }
            )
            model.release_cache()
            if (step + 1) % 16 == 0:
                print(
                    json.dumps(
                        {
                            "job": name,
                            "step": step + 1,
                            "total": steps,
                            "elapsed_seconds": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
        pilot.write_new(path / "training_trace.json", trace)
        training_seconds = time.monotonic() - started
        checkpoint = None
        if not resource:
            checkpoint = model.save(path / "checkpoint")
            del optimizer, scheduler, qvec, pvec, loss, retrieval_loss, anchor_loss
            gc.collect()
            model.release_cache()
            vectors = corpus_encode(model, docs, 512)
            _, queries = pilot.projected_inputs(set(plan["score_ids"]))
            qvectors = model.encode(
                [queries[q].strip() for q in plan["score_ids"]],
                kind="query",
                max_length=128,
                batch_size=64,
            )
            np.save(path / "corpus.npy", vectors)
            np.save(path / "queries.npy", qvectors)
            ranks = dense_rankings(qvectors, vectors, np.array(sorted(docs)), 300)
            ranks_out = []
            for q, dense in zip(plan["score_ids"], ranks, strict=True):
                hybrid = reciprocal_rank_fusion(
                    [[Hit(d, 0) for d in lexical[q][:300]], dense], 300, 60
                )
                ranks_out.append(
                    {
                        "query_id": q,
                        "dense": [h.doc_id for h in dense],
                        "hybrid": [h.doc_id for h in hybrid],
                    }
                )
            pilot.write_new(path / "rankings.json", ranks_out)
        check_base(plan)
        pilot.write_new(
            path / "terminal.json",
            {
                "state": "finished",
                "name": name,
                "spec": spec,
                "resource_only": resource,
                "plan_sha256": sha256_file(PLAN),
                "source_commit": source,
                "steps": steps,
                "examples_consumed": steps * plan["batch_size"],
                "query_positive_support_sha256": digest_rows(
                    [{k: r[k] for k in ("query_id", "positive")} for r in rows]
                ),
                "negative_schedule_sha256": terminal["schedule_digests"][schedule_key],
                "batch_schedule_sha256": digest_rows(indices[:steps]),
                "checkpoint_sha256": checkpoint,
                "hardware": device_profile(torch, "cuda"),
                "training_seconds": training_seconds,
                "elapsed_seconds": time.monotonic() - started,
                "score_gold_loaded": False,
                "hashes": {p.name: sha256_file(p) for p in path.iterdir() if p.is_file()},
            },
        )
        print(
            json.dumps(
                {
                    "job_finished": name,
                    "resource_only": resource,
                    "seconds": time.monotonic() - started,
                }
            ),
            flush=True,
        )
    except BaseException as exc:
        pilot.write_new(
            path / "failed.json", {"state": "failed", "exception_type": type(exc).__name__}
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "base", "resource", "job"))
    parser.add_argument("--name", choices=tuple(JOBS), default="reference")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "base":
        base_cache()
    else:
        job(args.name, resource=args.action == "resource")
