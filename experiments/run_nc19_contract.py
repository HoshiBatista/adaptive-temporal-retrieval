"""Factorial training-input contract study with fixed real-service score features."""

import argparse
import json
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import run_nc17_precision as pilot
import run_nc18_router as previous
from nc18_router_analysis import fit_candidates, predict

from temporalproof.data.source import DEFAULT_ARCHIVE, MEMBER, sha256_file
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.routing.adaptive import feature_row, version_features
from temporalproof.routing.features import extract_features
from temporalproof.service.engine import ranked

ROOT = Path("artifacts/nc19_contract_v1")
PLAN = Path("configs/experiments/nc19_contract_v1.json")
PROTOCOL = Path("docs/nc19_contract_protocol.md")
EXPORT = Path("experiments/results/nc19_contract_v1.json")
ARMS = ("known100", "unknown100", "known300", "unknown300")


def factorial(values):
    k1, u1, k3, u3 = (np.asarray(values[k]) for k in ARMS)
    if not k1.shape == u1.shape == k3.shape == u3.shape:
        raise ValueError("aligned factorial cells required")
    return {
        "unknown_minus_known_average": ((u1 - k1) + (u3 - k3)) / 2,
        "depth300_minus100_average": ((k3 - k1) + (u3 - u1)) / 2,
        "date_depth_interaction": (u3 - u1) - (k3 - k1),
    }


def prepare():
    old = pilot.read(previous.PLAN)
    pilot.check(old)
    files = [
        Path(__file__),
        PROTOCOL,
        previous.EXPORT,
        previous.TRAIN / "queries.npy",
        previous.TRAIN / "traces.jsonl",
        previous.TRAIN / "terminal.json",
        Path("experiments/nc18_router_analysis.py"),
    ]
    data = dict(old)
    data["hashes"] = old["hashes"] | {str(p): sha256_file(p) for p in files}
    data["arms"] = list(ARMS)
    data["scope"] = "Previously observed Company official-train factorial development"
    pilot.write_new(PLAN, data)


def training_features(plan):
    docs = pilot.documents()
    lexical = {
        r["query_id"]: r["hits"]
        for r in pilot.rows(Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl"))
    }
    _, queries = pilot.projected_inputs(set(plan["ids"]))
    times = {}
    with zipfile.ZipFile(DEFAULT_ARCHIVE) as archive, archive.open(MEMBER) as stream:
        for raw in stream:
            line = raw.decode()
            q = pilot.field(line, "index")
            if q in queries:
                match = re.search(r'"query_insert_time"\s*:\s*', line)
                if match is None:
                    raise ValueError("training timestamp absent")
                times[q] = json.JSONDecoder().raw_decode(line, match.end())[0]
    vectors = np.load(plan["cache"], mmap_mode="r")
    qvectors = np.load(previous.TRAIN / "queries.npy")
    traces = pilot.rows(previous.TRAIN / "traces.jsonl")
    rows = {arm: [] for arm in ARMS}
    for i, q in enumerate(plan["ids"]):
        sparse = [Hit(int(d), float(s)) for d, s in lexical[q]]
        dense = ranked(vectors @ qvectors[i], np.array(list(docs)), 300)
        hybrid = reciprocal_rank_fusion([sparse, dense], 300, 60)
        query = queries[q].strip()
        extra = version_features(query, [docs[h.doc_id].text for h in hybrid[:10]])
        for arm in ARMS:
            depth = 100 if arm.endswith("100") else 300
            row = feature_row(
                extract_features(
                    query,
                    None if arm.startswith("unknown") else times[q],
                    sparse[:depth],
                    dense[:depth],
                    hybrid[:depth],
                    docs,
                ),
                extra,
            )
            rows[arm].append(row)
        if rows["unknown300"][-1] != traces[i]["features"]:
            raise ValueError("real-service feature parity failed")
    return rows


def freeze():
    plan = pilot.read(PLAN)
    pilot.check(plan)
    if (
        ROOT.exists()
        or subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    ):
        raise ValueError("new root and clean committed source required")
    features = training_features(plan)
    values = previous.quality(previous.TRAIN, plan["ids"])
    groups = [plan["group_of"][str(q)] for q in plan["ids"]]
    scoring = pilot.rows(previous.SCORE / "traces.jsonl")
    models, masks = {}, {}
    for arm in ARMS:
        model = fit_candidates(features[arm], values["global_fused"] - values["fast"], groups)[
            "gain_full"
        ]
        score = predict({"gain": model}, [r["features"] for r in scoring])["gain"]
        models[arm] = model
        masks[arm] = (score > model["thresholds"]["0.5"]).tolist()
    ROOT.mkdir()
    pilot.write_new(ROOT / "training_features.json", features)
    pilot.write_new(
        ROOT / "frozen.json",
        {
            "models": models,
            "masks": masks,
            "plan_sha256": sha256_file(PLAN),
            "features_sha256": sha256_file(ROOT / "training_features.json"),
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "score_labels_loaded_for_fit": False,
        },
    )


def evaluate():
    plan, frozen = pilot.read(PLAN), pilot.read(ROOT / "frozen.json")
    pilot.check(plan)
    if frozen["plan_sha256"] != sha256_file(PLAN) or frozen["features_sha256"] != sha256_file(
        ROOT / "training_features.json"
    ):
        raise ValueError("frozen input drift")
    score_rows = [r["features"] for r in pilot.rows(previous.SCORE / "traces.jsonl")]
    values = previous.quality(previous.SCORE, plan["score_ids"])
    fast, deep = values["fast"], values["global_fused"]
    quality, summaries = {}, {}
    for arm in ARMS:
        model = frozen["models"][arm]
        mask = predict({"gain": model}, score_rows)["gain"] > model["thresholds"]["0.5"]
        if mask.tolist() != frozen["masks"][arm]:
            raise ValueError("pre-gold decisions differ")
        quality[arm] = np.where(mask, deep, fast)
        summaries[arm] = {"ndcg10": float(quality[arm].mean()), "deep_queries": int(mask.sum())}
    groups = [plan["score_group_of"][str(q)] for q in plan["score_ids"]]
    return {
        "scope": plan["scope"],
        "score_queries": len(groups),
        "score_groups": len(set(groups)),
        "source_commit": frozen["source_commit"],
        "plan_sha256": sha256_file(PLAN),
        "frozen_sha256": sha256_file(ROOT / "frozen.json"),
        "arms": summaries,
        "primary_family": {
            name: {
                "delta": float(delta.mean()),
                "interval_983333": grouped_interval_at(delta, groups, 1729, 4000, 1 - 0.05 / 3),
            }
            for name, delta in factorial(quality).items()
        },
        "new_neural_inference": False,
        "score_date_always_unknown": True,
        "targets_calibration_and_score_contract_held_fixed": True,
        "reserve_outcomes_opened": False,
        "service_changed": False,
        "warning": (
            "Conditional procedure effects on historical development; "
            "not population causality/NI."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "freeze", "evaluate", "verify"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "freeze":
        freeze()
    else:
        result = evaluate()
        if action == "verify":
            if result != pilot.read(EXPORT):
                raise ValueError("factorial replay differs")
            print("NC19 frozen decisions/quality/factorial replay passed")
        else:
            pilot.write_new(EXPORT, result)
            print(json.dumps(result["primary_family"]))
