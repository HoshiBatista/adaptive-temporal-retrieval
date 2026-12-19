"""Fixed development predictability controls on immutable matched NC18 traces."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import run_nc18_router as old
from nc18_router_analysis import (
    benefit_auc,
    group_folds,
    matched_top,
    policy_summary,
    validate_rows,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.routing.adaptive import FEATURE_NAMES
from temporalproof.routing.utility import feature_columns, feature_values

ROOT = Path("artifacts/nc24_predictability_v1")
EXPORT = Path("experiments/results/nc24_predictability_v1.json")
PROTOCOL = Path("docs/nc24_predictability_protocol_ru.md")


def inputs():
    plan = old.pilot.read(old.PLAN)
    old.pilot.check(plan)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    canonical = {q: str(min(g)) for g in split.groups["train"] for q in g}
    inner = old.pilot.read(Path("artifacts/router_nested_cuda_v1/inner0/fold.json"))
    partitions = [inner["fit_ids"], plan["ids"], plan["score_ids"]]
    groups = [{canonical[q] for q in ids} for ids in partitions]
    if any(groups[a] & groups[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("group leakage")
    for key, ids in [("group_of", plan["ids"]), ("score_group_of", plan["score_ids"])]:
        if plan[key] != {str(q): canonical[q] for q in ids}:
            raise ValueError("group mapping drift")
    for root in (old.TRAIN, old.SCORE):
        terminal = old.pilot.read(root / "terminal.json")
        if terminal["state"] != "finished":
            raise ValueError("incomplete collection")
        for name, digest in terminal["hashes"].items():
            if sha256_file(root / name) != digest:
                raise ValueError("collection hash drift")
    train, score = [old.pilot.rows(root / "traces.jsonl") for root in (old.TRAIN, old.SCORE)]
    if [r["query_id"] for r in train] != plan["ids"] or [r["query_id"] for r in score] != plan[
        "score_ids"
    ]:
        raise ValueError("query ordering drift")
    for rows in (train, score):
        validate_rows([r["features"] for r in rows])
    return plan, train, score


def fit_scores(x, target, train, score):
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=1),
    ).fit(x[train], target[train])
    return model.predict(score)


def decisions():
    plan, train, score = inputs()
    quality = old.quality(old.TRAIN, plan["ids"])
    gain = quality["global_fused"] - quality["fast"]
    groups = [plan["group_of"][str(q)] for q in plan["ids"]]
    result = {}
    subsets = {
        "full": FEATURE_NAMES,
        "no_temporal": feature_columns("no_temporal"),
        "no_version_density": [
            n
            for n in FEATURE_NAMES
            if n not in ("top10_mean_pairwise_jaccard", "top10_max_pairwise_jaccard")
        ],
    }
    indices = np.arange(len(train))
    for name, names in subsets.items():
        x = feature_values([r["features"] for r in train], names)
        z = feature_values([r["features"] for r in score], names)
        oof = np.empty(len(train))
        for a, b in group_folds(groups):
            oof[b] = fit_scores(x, gain, a, x[b])
        result[name] = {"score": fit_scores(x, gain, indices, z).tolist(), "oof": oof.tolist()}
    rng = np.random.default_rng(1729)
    x = feature_values([r["features"] for r in train], FEATURE_NAMES)
    z = feature_values([r["features"] for r in score], FEATURE_NAMES)
    result["shuffled"] = [
        fit_scores(x, rng.permutation(gain), indices, z).tolist() for _ in range(99)
    ]
    return result


def evaluate(frozen):
    plan, _, score = inputs()
    values = old.quality(old.SCORE, plan["score_ids"])
    fast, deep = values["fast"], values["global_fused"]
    gain = deep - fast
    ids = plan["score_ids"]
    count = len(ids) // 2
    masks = {
        n: matched_top(frozen["decisions"][n]["score"], ids, count)
        for n in ("full", "no_temporal", "no_version_density")
    }
    masks["density"] = matched_top(
        [r["features"]["top10_mean_pairwise_jaccard"] for r in score], ids, count
    )
    groups = [plan["score_group_of"][str(q)] for q in ids]
    primary = {}
    for name, delta in {
        "full_minus_random": (masks["full"] - count / len(ids)) * gain,
        "full_minus_density": (masks["full"].astype(int) - masks["density"]) * gain,
    }.items():
        primary[name] = {
            "delta": float(delta.mean()),
            "ci975": grouped_interval_at(delta, groups, 1729, 4000, 0.975),
        }
    shuffled = [
        float((fast + matched_top(s, ids, count) * gain).mean())
        for s in frozen["decisions"]["shuffled"]
    ]
    tq = old.quality(old.TRAIN, plan["ids"])
    tg = tq["global_fused"] - tq["fast"]
    return {
        "scope": "Previously exposed Company official-train development, fixed checkpoint",
        "queries": len(ids),
        "groups": len(set(groups)),
        "train_queries": len(tg),
        "frozen_sha256": sha256_file(ROOT / "frozen.json"),
        "primary_family": primary,
        "policies": {n: policy_summary(fast, deep, m, ids) for n, m in masks.items()},
        "oof_descriptive": {
            n: {
                "rmse": float(
                    np.sqrt(np.mean((np.array(frozen["decisions"][n]["oof"]) - tg) ** 2))
                ),
                "benefit_auc": benefit_auc(frozen["decisions"][n]["oof"], tg),
            }
            for n in ("full", "no_temporal", "no_version_density")
        },
        "shuffled_train_targets_descriptive": {
            "runs": 99,
            "means": shuffled,
            "quantiles_025_50_975": np.quantile(shuffled, [0.025, 0.5, 0.975]).tolist(),
            "formal_permutation_p_value": None,
        },
        "practical_margin": None,
        "reserve_outcomes_opened": False,
        "neural_seed_stability_measured": False,
        "new_neural_inference": False,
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
        output = decisions()
        ROOT.mkdir()
        old.pilot.write_new(
            ROOT / "frozen.json",
            {
                "decisions": output,
                "source_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "hashes": {str(p): sha256_file(p) for p in (Path(__file__), PROTOCOL, old.PLAN)},
                "score_gold_loaded_for_fit": False,
            },
        )
        print(sha256_file(ROOT / "frozen.json"))
        return
    frozen = old.pilot.read(ROOT / "frozen.json")
    for name, digest in frozen["hashes"].items():
        if sha256_file(Path(name)) != digest:
            raise ValueError("frozen source drift")
    if action == "verify" and decisions() != frozen["decisions"]:
        raise ValueError("training-only decision replay differs")
    result = evaluate(frozen)
    if action == "verify":
        if result != old.pilot.read(EXPORT):
            raise ValueError("quality replay differs")
        print("NC24 training/decisions/gold/group-interval replay passed")
    else:
        old.pilot.write_new(EXPORT, result)
        print(json.dumps(result["primary_family"]))


if __name__ == "__main__":
    main()
