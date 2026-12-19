"""Extended-budget source/checkpoint/embedding replay derived from NC20 checks."""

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
        or terminal["steps"] != plan["steps"]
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
        or terminal["batch_schedule_sha256"]
        != digest_rows(batch_schedule(rows, plan["steps"], plan["batch_size"]))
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


def evaluate():
    import run_nc27_training as wrapper

    wrapper.configure()
    plan = study.pilot.read(study.PLAN)
    base = study.check_base(plan)
    for name in plan["jobs"]:
        terminal = study.pilot.read(study.ROOT / name / "terminal.json")
        if terminal["state"] != "finished":
            raise ValueError("all ten jobs must finish before gold analysis")
    values = {name: checked(name, plan, base)[0] for name in plan["jobs"]}
    groups = [plan["score_group_of"][str(q)] for q in plan["score_ids"]]
    primary = {}
    for method in ("dense", "hybrid"):
        deltas = np.array(
            [
                values[f"matched_source{s}"][method]["ndcg10"]
                - values[f"matched_other{s}"][method]["ndcg10"]
                for s in (1729, 1730, 1731)
            ]
        )
        delta = deltas.mean(axis=0)
        primary[method] = {
            "delta": float(delta.mean()),
            "ci975": grouped_interval_at(delta, groups, 1729, 4000, 0.975),
            "per_seed_delta": [float(d.mean()) for d in deltas],
        }
    return {
        "scope": plan["scope"],
        "queries": len(groups),
        "groups": len(set(groups)),
        "steps": plan["steps"],
        "primary_family": primary,
        "means": {
            n: {m: {k: float(v.mean()) for k, v in ms.items()} for m, ms in methods.items()}
            for n, methods in values.items()
        },
        "reserve_outcomes_opened": False,
        "full_FC_replication": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    path = Path("experiments/results/nc27_training_v1.json")
    if args.verify:
        if result != study.pilot.read(path):
            raise ValueError("NC27 aggregate replay differs")
        print("NC27 full source/checkpoint/support/embedding/gold/group-CI replay passed")
    else:
        study.pilot.write_new(path, result)
        print(json.dumps(result["primary_family"]))
