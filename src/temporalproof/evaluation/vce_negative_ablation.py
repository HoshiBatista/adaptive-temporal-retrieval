"""Matched-support VCE negative-policy ablation on training/internal dev only."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, normalize, verify_split
from temporalproof.evaluation.baseline import _write_json, source_snapshot
from temporalproof.evaluation.error_decomposition import char_trigrams
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.evaluation.var_ce import families_to_score, family_rerank, fused_scores
from temporalproof.retrieval.portable_device import device_profile
from temporalproof.retrieval.portable_reranker import PortableCrossEncoder
from temporalproof.retrieval.version_families import families_from_pairs, pair_similarities
from temporalproof.training.contrastive import internal_dev_groups, make_batches
from temporalproof.training.listwise import train_epoch
from temporalproof.training.vce_ablation import POLICIES, matched_groups

CONFIG = Path("configs/experiments/vce_negative_ablation_cuda_v1.json")
CONFIG_SHA = "d7be259d733ce697c8c67ea425baf3af7bef90a9b1d4ecc3d4e9420d792abb92"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    if sha256_file(CONFIG) != CONFIG_SHA:
        raise ValueError("ablation protocol changed")
    c = json.loads(CONFIG.read_text())
    for key in ("r2b_candidates", "baseline_rows"):
        if sha256_file(Path(c[key])) != c[key + "_sha256"]:
            raise ValueError("frozen input changed")
    if sha256_file(Path(c["r3_weights"]) / "model.safetensors") != c["r3_sha256"]:
        raise ValueError("initial checkpoint changed")
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    verify_split(split, records, ARCHIVE_SHA256)
    dev = internal_dev_groups(split.groups["train"], c["seed"], c["internal_dev_modulus"])
    dev_ids = sorted(dev)
    if len(dev_ids) != c["expected_dev_queries"]:
        raise ValueError("internal-dev split changed")
    fit = set(split.query_ids("train")) - dev
    texts = {d.global_doc_id: d.text for r in records for d in r.docs_ko}
    forbidden = {normalize(t) for t in texts.values()}
    by_id = {r.index: r for r in records}
    synthetic = {}
    arms = {p: [] for p in POLICIES}
    for record in records:
        if record.index not in fit:
            continue
        groups = matched_groups(
            record.index,
            record.query_ko,
            [d.global_doc_id for d in record.docs_ko],
            set(record.gold_docs_final_global),
            texts,
            seed=c["seed"],
            tau=c["tau"],
            forbidden_keys=forbidden,
            synthetic=synthetic,
        )
        for p in POLICIES:
            arms[p].extend(groups[p])
    support = [(e.query_id, e.positive) for e in arms["real_only"]]
    if (
        len(support) != c["support"]["groups"]
        or hashlib.sha256(json.dumps(support).encode()).hexdigest()
        != c["support"]["support_sha256"]
    ):
        raise ValueError("common training-positive support changed")
    if any([(e.query_id, e.positive) for e in arm] != support for arm in arms.values()):
        raise ValueError("ablation arms have different positive support")
    if any(q not in fit for q, _ in support):
        raise ValueError("non-fit query used in training")
    candidates = {int(r["query_id"]): r["ranking"] for r in read_rows(Path(c["r2b_candidates"]))}
    baseline = {r["query_id"]: r["r3"] for r in read_rows(Path(c["baseline_rows"]))}
    if set(baseline) != set(dev_ids):
        raise ValueError("baseline query set changed")
    structures = {}
    for q in dev_ids:
        head = candidates[q][: c["family_depth"]]
        labels = families_from_pairs(
            len(head), pair_similarities([char_trigrams(texts[d]) for d in head]), c["tau"]
        )
        selected = families_to_score(labels, c["touch_top"], c["min_family_size"])
        members = [d for d, lab in zip(head, labels, strict=True) if lab in selected]
        structures[q] = (head, labels, selected, members)
    args.output.mkdir(parents=True)
    plan = {
        "config": c,
        "config_sha256": CONFIG_SHA,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": sha256_file(DEFAULT_SPLIT),
        "selected_dev_ids": dev_ids,
        "common_support_sha256": c["support"]["support_sha256"],
        "fit_queries": len({q for q, _ in support}),
        "groups_per_arm": len(support),
        "validation_or_test_used": False,
    }
    _write_json(args.output / "plan.json", plan)
    passage_text = texts | synthetic
    all_rows, training = {}, {}
    import torch
    from transformers import get_linear_schedule_with_warmup

    for policy in c["policies"]:
        print(f"START {policy}", flush=True)
        out = args.output / policy
        out.mkdir()
        model = PortableCrossEncoder(Path(c["r3_weights"]), device=c["device"], seed=c["seed"])
        if model.weights_sha256 != c["r3_sha256"]:
            raise ValueError("loaded checkpoint differs")
        torch.cuda.reset_peak_memory_stats()
        model.enable_gradient_checkpointing()
        batches = make_batches(arms[policy], c["batch_groups"], c["seed"], 1)
        optimizer = torch.optim.AdamW(
            model.model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"]
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(c["warmup_fraction"] * len(batches)), len(batches)
        )

        def step(loss, optimizer=optimizer, scheduler=scheduler, model=model):
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            model.release_cache()

        def logits(queries, passages, model=model):
            return model.logits(
                queries,
                passages,
                max_length=c["pair_max_length"],
                chunk_size=c["train_forward_chunk"],
                pad_multiple=c["train_pad_multiple"],
            )

        total_steps = len(batches)

        def progress(done, loss, policy=policy, total=total_steps):
            if done % 20 == 0:
                print(f"{policy} step {done}/{total} loss {loss:.4f}", flush=True)

        start = perf_counter()
        model.model.train()
        losses = train_epoch(batches, logits, passage_text, step, progress)
        seconds = perf_counter() - start
        checkpoint_sha = model.save(out / "checkpoint")
        predictions = []
        for position, q in enumerate(dev_ids):
            query = by_id[q].query_ko
            local = [d.global_doc_id for d in by_id[q].docs_ko]
            local_scores, _ = model.score(
                query,
                [texts[d] for d in local],
                max_length=c["pair_max_length"],
                batch_size=c["batch_size"],
            )
            local_rank = [
                local[i] for i in sorted(range(len(local)), key=lambda i: (-local_scores[i], i))
            ]
            head, labels, selected, members = structures[q]
            values, _ = model.score(
                query,
                [texts[d] for d in members],
                max_length=c["pair_max_length"],
                batch_size=c["batch_size"],
            )
            ce = dict(zip(members, values.tolist(), strict=True))
            rankings = {
                str(a): family_rerank(head, labels, selected, fused_scores(head, labels, ce, a))
                + candidates[q][c["family_depth"] :]
                for a in c["alphas"]
            }
            predictions.append(
                {
                    "query_id": q,
                    "local_ranked": local_rank,
                    "local_ids": local,
                    "local_scores": local_scores.tolist(),
                    "family_scores": ce,
                    "rankings": rankings,
                }
            )
            if (position + 1) % 100 == 0:
                print(f"{policy} evaluated {position + 1}/{len(dev_ids)}", flush=True)
        write_rows(out / "predictions.jsonl", predictions)
        rows = []
        for prediction in predictions:
            q = prediction["query_id"]
            gold = set(by_id[q].gold_docs_final_global)
            row = {
                "query_id": q,
                "pool_ndcg_at_10": ndcg_at_k(prediction["local_ranked"], gold, 10),
                "pool_success_at_1": float(prediction["local_ranked"][0] in gold),
            }
            for a in c["alphas"]:
                ranked = prediction["rankings"][str(a)]
                row[f"var_ce_a{a}_ndcg_at_10"] = ndcg_at_k(ranked, gold, 10)
                for k in (10, 100):
                    row[f"var_ce_a{a}_recall_at_{k}"] = recall_at_k(ranked, gold, k)
            rows.append(row)
        write_rows(out / "per_query.jsonl", rows)
        training[policy] = {
            "steps": len(losses),
            "groups": len(support),
            "mean_loss": float(np.mean(losses)),
            "first_loss": losses[0],
            "last_loss": losses[-1],
            "train_seconds": seconds,
            "checkpoint_sha256": checkpoint_sha,
            "device_profile": device_profile(torch, c["device"]),
            "real_negatives_used": sum(n >= 0 for e in arms[policy] for n in e.negatives),
            "synthetic_negatives_used": sum(n < 0 for e in arms[policy] for n in e.negatives),
        }
        all_rows[policy] = rows
        _write_json(out / "training.json", training[policy])
        del step, logits, progress, optimizer, scheduler, model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"DONE {policy}: {seconds:.1f}s train", flush=True)
    labels = [f"train:{min(g)}" for q in dev_ids for g in split.groups["train"] if q in g]
    means = {
        p: {m: float(np.mean([r[m] for r in rows])) for m in rows[0] if m != "query_id"}
        for p, rows in all_rows.items()
    }
    contrasts = {}
    for p in c["policies"][1:]:
        contrasts[p] = {}
        for metric in means[p]:
            delta = np.array([r[metric] for r in all_rows[p]]) - np.array(
                [r[metric] for r in all_rows["real_only"]]
            )
            contrasts[p][metric] = {
                "delta": float(delta.mean()),
                "interval_95": grouped_interval_at(
                    delta, labels, c["seed"], c["bootstrap_samples"], 0.95
                ),
                "family_interval": grouped_interval_at(
                    delta, labels, c["seed"], c["bootstrap_samples"], c["family_level"]
                ),
            }
    primary = "var_ce_a0.25_ndcg_at_10"
    summary = {
        "plan": plan,
        "training": training,
        "means": means,
        "contrasts_vs_real_only": contrasts,
        "query_count": len(dev_ids),
        "group_count": len(set(labels)),
        "baseline_r3_means": {
            m: float(np.mean([baseline[q][m] for q in dev_ids])) for m in baseline[dev_ids[0]]
        },
        "primary_harmful": {p: contrasts[p][primary]["family_interval"][1] < 0 for p in contrasts},
        "interpretation": (
            "matched-support development ablation; weak synthetic-negative labels; "
            "no independent quality claim"
        ),
    }
    _write_json(args.output / "summary.json", summary)
    print(json.dumps({"means": means, "primary_harmful": summary["primary_harmful"]}), flush=True)


if __name__ == "__main__":
    main()
