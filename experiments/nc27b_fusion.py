"""Exploratory paired analysis of negative sampling and BM25 on frozen NC27 ranks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from complete_nc27_analysis import canonical_groups
from run_nc16_candidates import projected_inputs

from temporalproof.data.source import DEFAULT_ARCHIVE, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion

RESULTS = Path("experiments/results")
EXPORT = RESULTS / "nc27b_fusion_v1.json"
PLAN = Path("configs/experiments/nc27_training_v1.json")
LEXICAL = Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl")
SEEDS = (1729, 1730, 1731)


def read(path):
    return json.loads(path.read_text())


def check(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"input drift: {path}")


def fuse(*lists):
    hits = [[Hit(d, 0) for d in row] for row in lists]
    return [h.doc_id for h in reciprocal_rank_fusion(hits, 300, 60)]


def rankings(plan, ids):
    check(LEXICAL, plan["hashes"][str(LEXICAL)])
    with LEXICAL.open() as stream:
        lexical = {
            r["query_id"]: [int(d) for d, _ in r["hits"][:300]] for r in map(json.loads, stream)
        }
    ranks = {"B": [lexical[q] for q in ids]}
    names = {"R": "random"}
    for seed in SEEDS:
        names[f"S{seed}"] = f"matched_source{seed}"
        names[f"O{seed}"] = f"matched_other{seed}"
    for code, name in names.items():
        terminal = read(RESULTS / f"nc27_{name}_terminal_v1.json")
        check(PLAN, terminal["plan_sha256"])
        path = Path("artifacts/nc27_training_v1") / name / "rankings.json"
        check(path, terminal["hashes"]["rankings.json"])
        rows = read(path)
        if [r["query_id"] for r in rows] != ids:
            raise ValueError("score ID drift")
        ranks[code] = [r["dense"] for r in rows]
        ranks["B" + code] = [fuse(b, d) for b, d in zip(ranks["B"], ranks[code], strict=True)]
        if ranks["B" + code] != [r["hybrid"] for r in rows]:
            raise ValueError("NC27 RRF drift")
    ranks["flat"] = [
        fuse(b, s, r) for b, s, r in zip(ranks["B"], ranks["S1729"], ranks["R"], strict=True)
    ]
    ranks["nested"] = [fuse(bs, r) for bs, r in zip(ranks["BS1729"], ranks["R"], strict=True)]
    return ranks, names


def contrasts(scores):
    def effect(code):
        return scores["B" + code] - scores[code]

    return {
        "interaction_source_random": effect("S1729") - effect("R"),
        "interaction_source_other": np.mean(
            [effect(f"S{s}") - effect(f"O{s}") for s in SEEDS], axis=0
        ),
        **{f"nested_minus_{k}": scores["nested"] - scores[k] for k in ("R", "BS1729", "flat")},
    }


def evaluate():
    plan = read(PLAN)
    check(DEFAULT_SPLIT, plan["hashes"][str(DEFAULT_SPLIT)])
    groups = canonical_groups(plan, SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text()))
    ids = plan["score_ids"]
    ranks, names = rankings(plan, ids)
    rank_hash = hashlib.sha256(json.dumps(ranks, sort_keys=True).encode()).hexdigest()
    gold = projected_inputs(set(ids), labels=True)
    scores, means = {}, {}
    for method, rows in ranks.items():
        scores[method] = np.array(
            [ndcg_at_k(row, gold[q], 10) for row, q in zip(rows, ids, strict=True)]
        )
        recall = [recall_at_k(row, gold[q], 100) for row, q in zip(rows, ids, strict=True)]
        means[method] = {
            "ndcg10": float(scores[method].mean()),
            "recall100": float(np.mean(recall)),
        }
    parent = RESULTS / "nc27_training_v1.json"
    check(parent, read(RESULTS / "nc27_completion_v1.json")["result_sha256"])
    reference = read(parent)["means"]
    for code, name in names.items():
        if (
            means[code] != reference[name]["dense"]
            or means["B" + code] != reference[name]["hybrid"]
        ):
            raise ValueError("NC27 metric drift")
    results = {}
    for label, delta in contrasts(scores).items():
        results[label] = {
            "mean": float(delta.mean()),
            "ci99": grouped_interval_at(delta, groups, 1729, 4000, 0.99),
            "positive_negative_ties": [
                int((delta > 1e-12).sum()),
                int((delta < -1e-12).sum()),
                int((abs(delta) <= 1e-12).sum()),
            ],
        }
    return {
        "scope": "post hoc Company train development, fixed NC27 models",
        "queries": len(ids),
        "groups": len(set(groups)),
        "rank_sha256": rank_hash,
        "hashes": {
            str(p): sha256_file(p)
            for p in (
                PLAN,
                LEXICAL,
                DEFAULT_ARCHIVE,
                parent,
                Path("docs/nc27b_fusion_protocol_ru.md"),
                Path("experiments/nc27b_fusion.py"),
            )
        },
        "means": means,
        "contrasts": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    if args.verify:
        if result != read(EXPORT):
            raise ValueError("NC27b replay differs")
        print("NC27b replay passed")
    else:
        write_new(EXPORT, result)
        print(json.dumps(result["contrasts"]))
