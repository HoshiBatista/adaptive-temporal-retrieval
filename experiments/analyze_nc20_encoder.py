"""CPU source/embedding/gold replay for the fixed NC20 and NC21 encoder pilots."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import run_nc20_encoder as study
from nc20_training_data import batch_schedule, digest_rows

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.dense_finetune import dense_rankings
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion


def checked(name, plan, base):
    root = study.ROOT / name
    terminal = study.pilot.read(root / "terminal.json")
    if terminal["state"] != "finished" or terminal["plan_sha256"] != sha256_file(study.PLAN):
        raise ValueError("unfinished or mismatched model run")
    if (
        terminal["spec"] != plan["jobs"][name]
        or terminal["steps"] != 128
        or terminal["resource_only"]
    ):
        raise ValueError("wrong fixed-budget model")
    profile = terminal["hardware"]
    if (
        profile["device"] != "cuda"
        or profile["dtype"] != "float32"
        or profile["tf32_matmul"]
        or profile["tf32_cudnn"]
    ):
        raise ValueError("wrong numerical/device profile")
    for path in (
        "experiments/run_nc20_encoder.py",
        "experiments/nc20_training_data.py",
        str(study.PLAN),
        str(study.PROTOCOL),
    ):
        if (
            subprocess.check_output(["git", "show", f"{terminal['source_commit']}:{path}"])
            != Path(path).read_bytes()
        ):
            raise ValueError("executed source/config drift")
    for file, digest in terminal["hashes"].items():
        if sha256_file(root / file) != digest:
            raise ValueError("model trace/array drift")
    if sha256_file(root / "checkpoint/model.safetensors") != terminal["checkpoint_sha256"]:
        raise ValueError("checkpoint drift")
    schedules = study.pilot.read(study.ROOT / "base/schedules.json")
    spec = terminal["spec"]
    key = f"all{spec['mining_seed']}" if spec["support"] == "all" else spec["support"]
    rows = schedules[key]
    support = [{k: r[k] for k in ("query_id", "positive")} for r in rows]
    if (
        terminal["query_positive_support_sha256"] != digest_rows(support)
        or terminal["negative_schedule_sha256"] != base["schedule_digests"][key]
        or terminal["batch_schedule_sha256"] != digest_rows(batch_schedule(rows))
    ):
        raise ValueError("training support/mining/batch audit failed")
    vectors = np.load(root / "corpus.npy", mmap_mode="r")
    queries = np.load(root / "queries.npy")
    records, docs, lexical = study.input_data(plan["fit_ids"])
    dense = dense_rankings(queries, vectors, np.array(sorted(docs)), 300)
    stored = study.pilot.read(root / "rankings.json")
    if [r["query_id"] for r in stored] != plan["score_ids"]:
        raise ValueError("score coverage differs")
    for row, semantic in zip(stored, dense, strict=True):
        q = row["query_id"]
        fused = reciprocal_rank_fusion([[Hit(d, 0) for d in lexical[q][:300]], semantic], 300, 60)
        if row["dense"] != [h.doc_id for h in semantic] or row["hybrid"] != [
            h.doc_id for h in fused
        ]:
            raise ValueError("corpus/query embedding rank replay differs")
    # Published score labels enter only after complete stored ranks have been replayed.
    gold = study.pilot.projected_inputs(set(plan["score_ids"]), labels=True)
    values = {
        method: {
            "ndcg10": np.array([ndcg_at_k(r[method], gold[r["query_id"]], 10) for r in stored]),
            "recall100": np.array(
                [recall_at_k(r[method], gold[r["query_id"]], 100) for r in stored]
            ),
        }
        for method in ("dense", "hybrid")
    }
    return values, terminal


def contrast(a, b, groups, family):
    delta = np.asarray(a) - np.asarray(b)
    return {
        "delta": float(delta.mean()),
        "confidence": 1 - 0.05 / family,
        "interval": grouped_interval_at(delta, groups, 1729, 2000, 1 - 0.05 / family),
        "gains_losses_ties": [
            int((delta > 1e-12).sum()),
            int((delta < -1e-12).sum()),
            int((abs(delta) <= 1e-12).sum()),
        ],
    }


def evaluate(stage):
    plan = study.pilot.read(study.PLAN)
    base = study.check_base(plan)
    names = (
        ("reference", "optimizer1730", "optimizer1731", "mining1730", "mining1731")
        if stage == 20
        else ("matched_source", "matched_other")
    )
    # Require all prespecified trajectories terminal before opening any new score labels.
    for name in names:
        if not (study.ROOT / name / "terminal.json").is_file():
            raise ValueError("entire frozen comparison must finish first")
    values, terminals = {}, {}
    for name in names:
        values[name], terminals[name] = checked(name, plan, base)
    groups = [plan["group_of"][str(q)] for q in plan["score_ids"]]
    summaries = {
        name: {
            "metrics": {
                m: {k: float(v.mean()) for k, v in metrics.items()}
                for m, metrics in methods.items()
            },
            "training_seconds": terminals[name]["training_seconds"],
            "elapsed_seconds": terminals[name]["elapsed_seconds"],
            "checkpoint_sha256": terminals[name]["checkpoint_sha256"],
            "terminal_sha256": sha256_file(study.ROOT / name / "terminal.json"),
        }
        for name, methods in values.items()
    }
    if stage == 20:
        comparisons = {
            f"{name}_minus_reference": contrast(
                values[name]["hybrid"]["ndcg10"], values["reference"]["hybrid"]["ndcg10"], groups, 4
            )
            for name in names[1:]
        }
        variability = {}
        for kind in ("optimizer", "mining"):
            points = [
                summaries[n]["metrics"]["hybrid"]["ndcg10"]
                for n in ("reference", f"{kind}1730", f"{kind}1731")
            ]
            variability[kind] = {
                "mean": float(np.mean(points)),
                "sample_sd_descriptive": float(np.std(points, ddof=1)),
                "range": [min(points), max(points)],
            }
        matching = None
    else:
        comparisons = {
            f"other_minus_source_{method}": contrast(
                values["matched_other"][method]["ndcg10"],
                values["matched_source"][method]["ndcg10"],
                groups,
                2,
            )
            for method in ("hybrid", "dense")
        }
        variability = None
        pairs = study.pilot.read(study.ROOT / "base/matching.json")["pairs"]
        matching = {
            "training_queries": base["common_queries"],
            "training_groups": base["common_groups"],
            "pairs": len(pairs),
            "mean_absolute_cosine_difference": float(
                np.mean([abs(p["cosine_difference"]) for p in pairs])
            ),
            "max_absolute_cosine_difference": base["max_abs_cosine_difference"],
            "length_ratio_range": [
                min(p["length_ratio"] for p in pairs),
                max(p["length_ratio"] for p in pairs),
            ],
        }
    return {
        "stage": stage,
        "scope": plan["scope"],
        "plan_sha256": sha256_file(study.PLAN),
        "score_queries": len(groups),
        "score_groups": len(set(groups)),
        "models": summaries,
        "primary_family": comparisons,
        "descriptive_variability": variability,
        "matching": matching,
        "reserved_outcomes_opened": False,
        "service_changed": False,
        "warning": (
            "Short-budget previously observed development; "
            "not population variance, temporal-validity proof or fresh confirmation."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(20, 21), type=int)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.stage)
    path = Path(f"experiments/results/nc{args.stage}_encoder_v1.json")
    if args.verify:
        if result != study.pilot.read(path):
            raise ValueError("encoder study replay differs")
        print(f"NC{args.stage} source/support/embedding/gold/paired-interval replay passed")
    else:
        study.pilot.write_new(path, result)
        print(json.dumps(result["primary_family"]))
