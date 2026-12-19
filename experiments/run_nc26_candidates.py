"""Fixed-count candidate selection with pre-CE features and train-only DCG targets."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import run_nc24_predictability as prior
from nc18_router_analysis import matched_top

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.metrics import ndcg_at_k
from temporalproof.evaluation.selective_latency import selective_fusion
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.evaluation.var_ce import fused_scores

ROOT = Path("artifacts/nc26_candidates_v1")
EXPORT = Path("experiments/results/nc26_candidates_v1.json")
PROTOCOL = Path("docs/nc26_candidate_protocol_ru.md")


def selected_fusion(fast, selected, logits):
    if len(selected) != 25 or len(set(selected)) != 25 or not set(selected) <= set(fast[:100]):
        raise ValueError("exactly25unique head100 candidates required")
    if set(logits) != set(selected) or not np.isfinite(list(logits.values())).all():
        raise ValueError("only selected finite CE logits allowed")
    ordered = [d for d in fast if d in logits]
    scores = fused_scores(fast, [0] * len(fast), logits, 0.25)
    reranked = iter(sorted(ordered, key=lambda d: -scores[d]))
    return [next(reranked) if d in logits else d for d in fast]


def features(plan, rows, root, docs, vectors, positions, lexical):
    queries = np.load(root / "queries.npy")
    if len(queries) != len(rows):
        raise ValueError("query vector coverage differs")
    output = []
    for i, r in enumerate(rows):
        head = r["rankings"]["fast"][:100]
        sparse = {int(d): j + 1 for j, (d, _) in enumerate(lexical[r["query_id"]])}
        dense = prior.old.pilot.ranked(vectors @ queries[i], np.array(list(docs)), 300)
        dense_rank = {h.doc_id: j + 1 for j, h in enumerate(dense)}
        v = np.asarray(vectors[[positions[d] for d in head]])
        similarities = v @ v.T
        np.fill_diagonal(similarities, -np.inf)
        near = similarities.max(axis=1)
        output.append(
            [
                [
                    j / 100,
                    sparse.get(d, 301) / 300,
                    dense_rank.get(d, 301) / 300,
                    float(v[j] @ queries[i]),
                    float(near[j]),
                    float(np.log1p(len(docs[d].text))),
                ]
                for j, d in enumerate(head)
            ]
        )
    return np.array(output)


def decisions():
    plan, train, score = prior.inputs()
    docs = prior.old.pilot.documents()
    vectors = np.load(plan["cache"], mmap_mode="r")
    positions = {d: i for i, d in enumerate(docs)}
    lexical = {
        r["query_id"]: r["hits"]
        for r in prior.old.pilot.rows(Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl"))
    }
    x = features(plan, train, prior.old.TRAIN, docs, vectors, positions, lexical)
    z = features(plan, score, prior.old.SCORE, docs, vectors, positions, lexical)
    gold = prior.old.pilot.projected_inputs(set(plan["ids"]), labels=True)
    targets = []
    for r in train:
        q = r["query_id"]
        fast = r["rankings"]["fast"]
        deep = r["rankings"]["global_fused"]
        rank = {d: i for i, d in enumerate(deep)}
        ideal = sum(1 / np.log2(j + 2) for j in range(min(10, len(gold[q]))))

        def discount(i):
            return 1 / np.log2(i + 2) if i < 10 else 0

        targets.extend(
            [
                (discount(rank[d]) - discount(i)) / ideal if d in gold[q] and ideal else 0
                for i, d in enumerate(fast[:100])
            ]
        )
    predicted = prior.fit_scores(
        x.reshape(-1, 6), np.array(targets), np.arange(len(targets)), z.reshape(-1, 6)
    ).reshape(-1, 100)
    rng = np.random.default_rng(1729)
    masks = {
        name: [] for name in ("top25", "random25", "uncertainty25", "near_duplicate25", "learned25")
    }
    for i, r in enumerate(score):
        head = r["rankings"]["fast"][:100]
        scores = {
            "top25": -np.arange(100),
            "random25": rng.random(100),
            "uncertainty25": abs(z[i, :, 1] - z[i, :, 2]),
            "near_duplicate25": z[i, :, 4],
            "learned25": predicted[i],
        }
        for name, value in scores.items():
            mask = matched_top(value, head, 25)
            masks[name].append([d for d, keep in zip(head, mask, strict=True) if keep])
    return masks


def evaluate(frozen):
    plan, _, rows = prior.inputs()
    gold = prior.old.pilot.projected_inputs(set(plan["score_ids"]), labels=True)
    values = {name: [] for name in frozen["decisions"]}
    for i, r in enumerate(rows):
        for name, selections in frozen["decisions"].items():
            chosen = selections[i]
            logits = {d: r["ce_logits"][str(d)] for d in chosen}
            ranking = selected_fusion(r["rankings"]["fast"], chosen, logits)
            if name == "top25" and ranking != selective_fusion(r["rankings"]["fast"], logits, 25):
                raise ValueError("top25 parity differs")
            values[name].append(ndcg_at_k(ranking, gold[r["query_id"]], 10))
    groups = [plan["score_group_of"][str(q)] for q in plan["score_ids"]]
    primary = {}
    for name in ("top25", "random25"):
        delta = np.array(values["learned25"]) - values[name]
        primary[f"learned_minus_{name}"] = {
            "delta": float(delta.mean()),
            "ci975": grouped_interval_at(delta, groups, 1729, 4000, 0.975),
        }
    return {
        "scope": "Historically exposed official-train candidate-selection development",
        "queries": len(rows),
        "groups": len(set(groups)),
        "train_queries": len(plan["ids"]),
        "ce_pairs_proxy_each": 25 * len(rows),
        "primary_family": primary,
        "mean_ndcg10": {n: float(np.mean(v)) for n, v in values.items()},
        "frozen_sha256": sha256_file(ROOT / "frozen.json"),
        "new_neural_inference": False,
        "reserve_outcomes_opened": False,
        "latency_measured": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "evaluate", "verify"])
    action = parser.parse_args().action
    if action == "freeze":
        if (
            ROOT.exists()
            or subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ):
            raise ValueError("new root and clean committed source required")
        value = decisions()
        ROOT.mkdir()
        prior.old.pilot.write_new(
            ROOT / "frozen.json",
            {
                "decisions": value,
                "source_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "hashes": {
                    str(p): sha256_file(p) for p in (Path(__file__), Path(prior.__file__), PROTOCOL)
                },
                "score_gold_loaded_for_fit": False,
            },
        )
        print(sha256_file(ROOT / "frozen.json"))
        return
    frozen = prior.old.pilot.read(ROOT / "frozen.json")
    for p, digest in frozen["hashes"].items():
        if sha256_file(Path(p)) != digest:
            raise ValueError("source drift")
    if action == "verify" and decisions() != frozen["decisions"]:
        raise ValueError("training/selection drift")
    result = evaluate(frozen)
    if action == "verify":
        if result != prior.old.pilot.read(EXPORT):
            raise ValueError("quality replay drift")
        print("NC26 features/training/selection/rank/gold/group-CI replay passed")
    else:
        prior.old.pilot.write_new(EXPORT, result)
        print(json.dumps(result["primary_family"]))


if __name__ == "__main__":
    main()
