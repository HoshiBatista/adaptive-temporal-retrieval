"""Six group-nested CE-only size interventions, fixed fast pools and shared full reference."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from nc8_saved_diagnostics import sign_table

from temporalproof.evaluation import nested_fold as nf
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.selective_latency import selective_fusion
from temporalproof.evaluation.transfer_t1 import grouped_interval_at

ROOT = Path("artifacts/nc8_ce_size_v1")
PROTOCOL = Path("docs/nc8_ce_size_protocol.md")
REFERENCE = Path("artifacts/router_nested_cuda_v1/inner0")
PLAN = Path("configs/experiments/nc8_ce_size_v1.json")
CONFIG = Path("configs/experiments/cuda_20261201/r3_cross_encoder.json")


def make_plan(old, split):
    jobs = {}
    for seed in (1729, 1730, 1731):
        for cap, ids in subsets(split.groups["train"], old["fold"]["fit_ids"], seed).items():
            jobs[f"subset{seed}_n{cap}"] = {"selection_seed": seed, "cap": int(cap), "fit_ids": ids}
    score = set(old["fold"]["score_ids"])
    fit = set(old["fold"]["fit_ids"])
    if any(set(g) & fit and set(g) & score for g in split.groups["train"]):
        raise ValueError("fit/score group overlap")
    return {
        "jobs": jobs,
        "optimization_seed": 1729,
        "score_ids": old["fold"]["score_ids"],
        "full_fit_ids": old["fold"]["fit_ids"],
        "reference_summary_sha256": nf.sha256_file(REFERENCE / "summary.json"),
        "config_sha256": nf.sha256_file(CONFIG),
        "archive_sha256": nf.ARCHIVE_SHA256,
        "split_sha256": nf.sha256_file(nf.DEFAULT_SPLIT),
    }


def subsets(groups, fit_ids, seed, caps=(400, 800)):
    fit = set(fit_ids)
    eligible = [sorted(g) for g in groups if set(g) <= fit]
    if set(q for g in eligible for q in g) != fit:
        raise ValueError("fit boundary cuts group")
    ordered = sorted(
        eligible, key=lambda g: (hashlib.sha256(f"{seed}:size:{min(g)}".encode()).digest(), min(g))
    )
    result = {}
    for cap in caps:
        chosen = []
        for g in ordered:
            if len(chosen) + len(g) > cap:
                break
            chosen.extend(g)
        result[str(cap)] = sorted(chosen)
    return result


def reference():
    manifest = json.loads(
        Path("experiments/results/router_nested_cuda_v1/manifest.json").read_text()
    )
    summary = json.loads((REFERENCE / "summary.json").read_text())
    if nf.sha256_file(REFERENCE / "summary.json") != manifest["upstream_summary_sha256"]["inner0"]:
        raise ValueError("reference summary changed")
    for file, key in (
        ("predictions.jsonl", "predictions_sha256"),
        ("outcomes.jsonl", "outcomes_sha256"),
        ("r3_checkpoint/model.safetensors", "r3_checkpoint_sha256"),
    ):
        if nf.sha256_file(REFERENCE / file) != summary[key]:
            raise ValueError("reference input changed")
    return summary


def job(name):
    import torch

    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    plan = json.loads((ROOT / "plan.json").read_text())
    spec = plan["jobs"][name]
    old = reference()
    fit_ids = spec["fit_ids"]
    score = old["fold"]["score_ids"]
    if set(fit_ids) & set(score):
        raise ValueError("held-out contamination")
    archive = nf.load_archive_records(nf.DEFAULT_ARCHIVE)
    if nf.sha256_file(nf.DEFAULT_ARCHIVE) != plan["archive_sha256"]:
        raise ValueError("archive drift")
    records = {r.index: r for r in archive}
    texts = {d.global_doc_id: d.text for r in archive for d in r.docs_ko}
    keys = {d: nf.normalize(t) for d, t in texts.items()}
    lexical = {
        r["query_id"]: [nf.Hit(d, s) for d, s in r["hits"]]
        for r in nf.read_rows(Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl"))
    }
    if (
        nf.sha256_file(Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl"))
        != old["lexical_sha256"]
    ):
        raise ValueError("lexical drift")
    config = nf.RerankConfig.model_validate_json(CONFIG.read_text())
    out = ROOT / name
    out.mkdir(exist_ok=False)

    def note(s):
        print(f"[{time.strftime('%H:%M:%S')}] {name}: {s}", flush=True)

    model = PortableCrossEncoder(device="cuda", seed=config.seed)
    epochs = nf.fit_model(
        model, records, fit_ids, lexical, texts, keys, config, cross_encoder=True, note=note
    )
    if len(epochs) != 2 or any(e["dropped_short_pool"] for e in epochs):
        raise ValueError("unexpected epoch schedule or dropped examples")
    checkpoint = model.save(out / "checkpoint")
    predictions = nf.read_rows(REFERENCE / "predictions.jsonl")
    if [r["query_id"] for r in predictions] != score:
        raise ValueError("reference query order mismatch")
    with (out / "predictions.jsonl").open("x") as stream:
        for i, row in enumerate(predictions):
            q = row["query_id"]
            fast = row["rankings"]["fast"]
            values, _ = model.score(
                records[q].query_ko,
                [texts[d] for d in fast[:100]],
                max_length=config.pair_max_length,
                batch_size=config.inference_batch_size,
            )
            ranking = selective_fusion(
                fast, dict(zip(fast[:100], values.tolist(), strict=True)), 100
            )
            stream.write(
                json.dumps({"query_id": q, "ranking": ranking, "logits": values.tolist()}) + "\n"
            )
            if (i + 1) % 100 == 0:
                note(f"scored{i + 1}/{len(predictions)}")
    rows = []
    for row in nf.read_rows(out / "predictions.jsonl"):
        gold = set(records[row["query_id"]].gold_docs_final_global)
        rows.append(
            {
                "query_id": row["query_id"],
                "ndcg_at_10": ndcg_at_k(row["ranking"], gold, 10),
                "recall_at_10": recall_at_k(row["ranking"], gold, 10),
                "recall_at_100": recall_at_k(row["ranking"], gold, 100),
            }
        )
    nf.write_rows(out / "outcomes.jsonl", rows)
    write_new(
        out / "summary.json",
        {
            "fit_queries": len(fit_ids),
            "score_queries": len(rows),
            "epochs": epochs,
            "checkpoint_sha256": checkpoint,
            "predictions_sha256": nf.sha256_file(out / "predictions.jsonl"),
            "outcomes_sha256": nf.sha256_file(out / "outcomes.jsonl"),
            "reference_sha256": nf.sha256_file(REFERENCE / "summary.json"),
            "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
            "hardware": nf.device_profile(torch, "cuda"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.job:
        job(args.job)
        return
    old = reference()
    split = nf.SplitManifest.model_validate_json(nf.DEFAULT_SPLIT.read_text())
    plan = make_plan(old, split)
    if args.prepare:
        write_new(PLAN, plan)
        return
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        parser.error("commit source/protocol first")
    if json.loads(PLAN.read_text()) != plan:
        raise ValueError("preregistered plan drift")
    jobs = plan["jobs"]
    ROOT.mkdir(parents=True, exist_ok=False)
    write_new(
        ROOT / "plan.json",
        plan,
    )
    pinned = {
        str(p): nf.sha256_file(p)
        for p in (
            PROTOCOL,
            Path(__file__),
            Path(__file__).with_name("nc8_saved_diagnostics.py"),
            PLAN,
            CONFIG,
            nf.DEFAULT_SPLIT,
            ROOT / "plan.json",
        )
    }
    state = {"state": "preparing", "jobs": [], "started_utc": datetime.now(UTC).isoformat()}
    started = time.monotonic()

    def save():
        state["updated_utc"] = datetime.now(UTC).isoformat()
        state["elapsed_seconds"] = time.monotonic() - started
        temp = ROOT / "status.tmp"
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(ROOT / "status.json")

    def unchanged():
        if source_snapshot(Path.cwd())["source_snapshot_sha256"] != source[
            "source_snapshot_sha256"
        ] or any(nf.sha256_file(Path(p)) != h for p, h in pinned.items()):
            raise ValueError("source/protocol/plan drift")

    save()
    try:
        env = os.environ.copy()
        env.update(
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        for name in jobs:
            unchanged()
            entry = {"job": name, "state": "running"}
            state["jobs"].append(entry)
            state.update(state="running", current_job=name)
            save()
            remaining = 5400 - (time.monotonic() - started)
            if remaining <= 0:
                raise subprocess.TimeoutExpired("NC8 CE budget", 5400)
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
                raise RuntimeError("CE size job failed")
        unchanged()
        reference()
        baseline = {r["query_id"]: r for r in nf.read_rows(REFERENCE / "outcomes.jsonl")}
        group = json.loads(Path("configs/splits/router_nested_train_v1.json").read_text())[
            "group_of"
        ]
        ids = old["fold"]["score_ids"]
        labels = [str(group[str(q)]) for q in ids]
        comparisons = {}
        for name, spec in jobs.items():
            summary_path = ROOT / name / "summary.json"
            summary = json.loads(summary_path.read_text())
            for path, key in (
                ("outcomes.jsonl", "outcomes_sha256"),
                ("predictions.jsonl", "predictions_sha256"),
                ("checkpoint/model.safetensors", "checkpoint_sha256"),
            ):
                if nf.sha256_file(ROOT / name / path) != summary[key]:
                    raise ValueError("completed job artifact drift")
            rows = {r["query_id"]: r for r in nf.read_rows(ROOT / name / "outcomes.jsonl")}
            if set(rows) != set(ids):
                raise ValueError("diagnostic coverage mismatch")
            delta = np.array(
                [
                    baseline[q]["quality"]["global_fused"]["ndcg_at_10"] - rows[q]["ndcg_at_10"]
                    for q in ids
                ]
            )
            comparisons[name] = {
                "actual_fit_queries": len(spec["fit_ids"]),
                "subset_metrics": {
                    metric: float(np.mean([rows[q][metric] for q in ids]))
                    for metric in ("ndcg_at_10", "recall_at_10", "recall_at_100")
                },
                "full_reference_ndcg_at_10": float(
                    np.mean([baseline[q]["quality"]["global_fused"]["ndcg_at_10"] for q in ids])
                ),
                "full_minus_subset_ndcg_delta": float(delta.mean()),
                "conditional_group_interval": grouped_interval_at(
                    delta, labels, 1729, 2000, 1 - 0.05 / 6
                ),
                "interval_level": 1 - 0.05 / 6,
                "summary_sha256": nf.sha256_file(ROOT / name / "summary.json"),
                "full_gains_regressions_ties_vs_subset": [
                    int((delta > 1e-12).sum()),
                    int((delta < -1e-12).sum()),
                    int((abs(delta) <= 1e-12).sum()),
                ],
                "gain_target_stability_subset_vs_full": sign_table(
                    [
                        rows[q]["ndcg_at_10"] - baseline[q]["quality"]["fast"]["ndcg_at_10"]
                        for q in ids
                    ],
                    [
                        baseline[q]["quality"]["global_fused"]["ndcg_at_10"]
                        - baseline[q]["quality"]["fast"]["ndcg_at_10"]
                        for q in ids
                    ],
                ),
            }
        write_new(
            Path("experiments/results/nc8_ce_size_v1.json"),
            {
                "stage": "NC8_CE_DATA_SIZE_DIAGNOSTIC",
                "scope": (
                    "fixed E5/pools, dependent development contrasts; "
                    "not global train-size generalization"
                ),
                "source_commit": source["git_commit"],
                "source_snapshot_sha256": source["source_snapshot_sha256"],
                "protocol_sha256": nf.sha256_file(PROTOCOL),
                "plan_sha256": nf.sha256_file(ROOT / "plan.json"),
                "score_queries": len(ids),
                "groups": len(set(labels)),
                "comparisons": comparisons,
                "full_reference_reused": True,
                "new_final_or_transfer_inference": False,
            },
        )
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
