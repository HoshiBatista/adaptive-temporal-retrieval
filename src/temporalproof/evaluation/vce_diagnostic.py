"""Paired retrospective diagnosis of version CE on internal training dev only."""

import argparse
import gc
import json
from collections import Counter
from pathlib import Path

import numpy as np

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, verify_split
from temporalproof.evaluation.baseline import _write_json, source_snapshot
from temporalproof.evaluation.error_decomposition import char_trigrams
from temporalproof.evaluation.metrics import ndcg_at_k
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.evaluation.var_ce import families_to_score, family_rerank, fused_scores
from temporalproof.retrieval.portable_reranker import PortableCrossEncoder
from temporalproof.retrieval.version_families import families_from_pairs, pair_similarities
from temporalproof.routing.cross_validation import grouped_interval
from temporalproof.training.contrastive import internal_dev_groups

CONFIG = Path("configs/experiments/vce_diagnostic_cuda_v1.json")
CONFIG_SHA = "03b180ce67641b7390135f5af903e5dc3415b57fb6a64dd3d32d30a33b19d777"


def source_mixture(members, source_of):
    """Record provenance is a diagnostic proxy, not gold version-family identity."""
    if not members or len(members) != len(set(members)):
        raise ValueError("requires unique nonempty family members")
    counts = Counter(source_of[d] for d in members)
    return {
        "members": len(members),
        "source_records": len(counts),
        "dominant_source_fraction": max(counts.values()) / len(members),
    }


def quadrant(pool_delta, ranking_delta):
    def sign(value):
        return "up" if value > 1e-12 else "down" if value < -1e-12 else "same"

    return sign(pool_delta) + "_pool_" + sign(ranking_delta) + "_retrieval"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    if sha256_file(CONFIG) != CONFIG_SHA:
        raise ValueError("diagnostic config changed")
    config = json.loads(CONFIG.read_text())
    candidate_path = Path(config["candidate_path"])
    if sha256_file(candidate_path) != config["candidate_sha256"]:
        raise ValueError("candidate pools changed")
    vce_summary_path = Path(config["vce_weights"]).parent / "summary.json"
    if sha256_file(vce_summary_path) != config["vce_summary_sha256"]:
        raise ValueError("original development summary changed")
    original = json.loads(vce_summary_path.read_text())
    for name in ("r3", "vce"):
        if (
            sha256_file(Path(config[name + "_weights"]) / "model.safetensors")
            != config[name + "_sha256"]
        ):
            raise ValueError("checkpoint changed")
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    verify_split(split, records, ARCHIVE_SHA256)
    dev = internal_dev_groups(split.groups["train"], config["seed"], config["internal_dev_modulus"])
    ids = sorted(q for q in split.query_ids("train") if q in dev)
    if len(ids) != config["expected_queries"]:
        raise ValueError("internal-dev selection changed")
    groups = {q: f"train:{min(g)}" for g in split.groups["train"] for q in g}
    by_id = {r.index: r for r in records}
    texts = {d.global_doc_id: d.text for r in records for d in r.docs_ko}
    source_of = {d.global_doc_id: r.index for r in records for d in r.docs_ko}
    candidates = {int(r["query_id"]): r["ranking"] for r in read_rows(candidate_path)}
    args.output.mkdir(parents=True)
    plan = {
        "config": config,
        "config_sha256": CONFIG_SHA,
        "selected_query_ids": ids,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": sha256_file(DEFAULT_SPLIT),
    }
    _write_json(args.output / "plan.json", plan)
    structures = []
    family_rows = []
    for q in ids:
        head = candidates[q][: config["family_depth"]]
        labels = families_from_pairs(
            len(head), pair_similarities([char_trigrams(texts[d]) for d in head]), config["tau"]
        )
        selected = families_to_score(labels, config["touch_top"], config["min_family_size"])
        structures.append(
            {
                "query_id": q,
                "head": head,
                "labels": labels,
                "members": [d for d, lab in zip(head, labels, strict=True) if lab in selected],
            }
        )
        for lab in sorted(selected):
            members = [d for d, label in zip(head, labels, strict=True) if label == lab]
            family_rows.append({"query_id": q, "family": lab, **source_mixture(members, source_of)})
    write_rows(args.output / "families.jsonl", family_rows)
    predictions = []
    for name in ("r3", "vce"):
        model = PortableCrossEncoder(
            Path(config[name + "_weights"]), device=config["device"], seed=config["seed"]
        )
        for position, row in enumerate(structures):
            q = row["query_id"]
            query = by_id[q].query_ko
            local = [d.global_doc_id for d in by_id[q].docs_ko]
            local_scores, _ = model.score(
                query,
                [texts[d] for d in local],
                max_length=config["pair_max_length"],
                batch_size=config["batch_size"],
            )
            local_ranked = sorted(
                zip(local, local_scores, strict=True), key=lambda v: (-v[1], local.index(v[0]))
            )
            scores, _ = model.score(
                query,
                [texts[d] for d in row["members"]],
                max_length=config["pair_max_length"],
                batch_size=config["batch_size"],
            )
            ce = dict(zip(row["members"], scores.tolist(), strict=True))
            selected = families_to_score(
                row["labels"], config["touch_top"], config["min_family_size"]
            )
            ranks = {}
            for alpha in config["alphas"]:
                ranks[str(alpha)] = (
                    family_rerank(
                        row["head"],
                        row["labels"],
                        selected,
                        fused_scores(row["head"], row["labels"], ce, alpha),
                    )
                    + candidates[q][config["family_depth"] :]
                )
            predictions.append(
                {
                    "query_id": q,
                    "model": name,
                    "local_ranked": [d for d, _ in local_ranked],
                    "rankings": ranks,
                }
            )
            if (position + 1) % 50 == 0:
                print(f"{name}: {position + 1}/{len(ids)}", flush=True)
        del model
        gc.collect()
        import torch

        torch.cuda.empty_cache()
    write_rows(args.output / "predictions.jsonl", predictions)
    # Qrels enter only after both models' predictions have been saved.
    keyed = {(r["model"], r["query_id"]): r for r in predictions}
    rows = []
    for q in ids:
        gold = set(by_id[q].gold_docs_final_global)
        row = {"query_id": q, "fast_ndcg_at_10": ndcg_at_k(candidates[q], gold, 10)}
        for name in ("r3", "vce"):
            pred = keyed[name, q]
            row[name] = {
                "pool_ndcg_at_10": ndcg_at_k(pred["local_ranked"], gold, 10),
                "pool_success_at_1": float(pred["local_ranked"][0] in gold),
                **{
                    f"var_ce_a{a}_ndcg_at_10": ndcg_at_k(pred["rankings"][str(a)], gold, 10)
                    for a in config["alphas"]
                },
            }
        rows.append(row)
    write_rows(args.output / "per_query.jsonl", rows)
    means = {
        name: {metric: float(np.mean([r[name][metric] for r in rows])) for metric in rows[0][name]}
        for name in ("r3", "vce")
    }
    for name, old_key in (("r3", "internal_dev_before"), ("vce", "internal_dev_after")):
        if any(
            abs(value - original[old_key][metric]) > 1e-12 for metric, value in means[name].items()
        ):
            raise ValueError("development mean parity failed; preserve evidence and investigate")
    contrasts = {}
    for metric in means["r3"]:
        delta = [r["vce"][metric] - r["r3"][metric] for r in rows]
        contrasts[metric] = {
            "delta": float(np.mean(delta)),
            "paired_group_95_interval": grouped_interval(
                delta, [groups[q] for q in ids], config["seed"], config["bootstrap_samples"]
            ),
        }
    quadrants = Counter(
        quadrant(
            r["vce"]["pool_ndcg_at_10"] - r["r3"]["pool_ndcg_at_10"],
            r["vce"]["var_ce_a0.25_ndcg_at_10"] - r["r3"]["var_ce_a0.25_ndcg_at_10"],
        )
        for r in rows
    )
    summary = {
        "plan": plan,
        "query_count": len(ids),
        "group_count": len({groups[q] for q in ids}),
        "means": means,
        "contrasts_vce_minus_r3": contrasts,
        "mean_parity_verified": True,
        "pool_retrieval_quadrants": dict(quadrants),
        "selected_families": len(family_rows),
        "multi_source_record_families": sum(r["source_records"] > 1 for r in family_rows),
        "family_provenance_note": (
            "source records are not gold version-chain labels; "
            "unjudged is not necessarily irrelevant"
        ),
    }
    _write_json(args.output / "summary.json", summary)
    print(json.dumps({"contrasts": contrasts, "quadrants": dict(quadrants)}))


if __name__ == "__main__":
    main()
