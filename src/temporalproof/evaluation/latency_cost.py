"""NC6-P: collect train OOF GPU costs, freeze cost policies, then replay fresh outer costs."""

import argparse
import gc
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.budget_pilot import BUDGETS, prefix_fusion
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.pilot import read_rows
from temporalproof.evaluation.rerank_finetune import latency_summary
from temporalproof.evaluation.selective_latency import method_order, selective_fusion
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.retrieval.portable_device import device_profile
from temporalproof.retrieval.reranker import MINILM
from temporalproof.routing.budget import predict_gains, shuffled_expectation
from temporalproof.routing.latency_cost import (
    calibrate_cost,
    choose_cost,
    fit_cost_model,
    length_features,
    predict_costs,
)
from temporalproof.training.nested_plan import NestedConfig, load_plan

PROTOCOL = Path("docs/nc6_latency_cost_protocol.md")


def load_inputs(config, plan, name):
    root = Path(config.root) / name
    committed = json.loads(
        Path("experiments/results/router_nested_cuda_v1/manifest.json").read_text()
    )
    summary = json.loads((root / "summary.json").read_text())
    fold = next(f for f in plan["folds"] if f["name"] == name)
    if (
        sha256_file(root / "summary.json") != committed["upstream_summary_sha256"][name]
        or summary["fold"] != fold
        or sha256_file(root / "predictions.jsonl") != summary["predictions_sha256"]
        or sha256_file(root / "r3_checkpoint/model.safetensors") != summary["r3_checkpoint_sha256"]
    ):
        raise ValueError("frozen N1 fold inputs/weights changed")
    rows = read_rows(root / "predictions.jsonl")
    if [r["query_id"] for r in rows] != fold["score_ids"]:
        raise ValueError("fold partition mismatch")
    return rows, summary


def collect(config, name, rows, summary, records, texts, root, torch, update):
    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    ce = PortableCrossEncoder(Path(config.root) / name / "r3_checkpoint", device="cuda", seed=1729)
    if ce.weights_sha256 != summary["r3_checkpoint_sha256"]:
        raise ValueError("loaded CE checkpoint mismatch")

    def request(row, k, model):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        fast = row["rankings"]["fast"]
        logits, _ = model.score(
            records[row["query_id"]].query_ko,
            [texts[d] for d in fast[:k]],
            max_length=384,
            batch_size=64,
        )
        values = logits.tolist()
        ranking = selective_fusion(fast, dict(zip(fast[:k], values, strict=True)), k)
        torch.cuda.synchronize()
        return {
            "query_id": row["query_id"],
            "k": k,
            "seconds": time.perf_counter() - tick,
            "logits": values,
            "ranking": ranking,
        }

    for row in rows[:3]:
        for k in BUDGETS[1:]:
            request(row, k, ce)
    torch.cuda.reset_peak_memory_stats()
    with (root / f"{name}.jsonl").open("x") as stream:
        for i, row in enumerate(rows):
            for k in method_order(i, 0):
                stream.write(json.dumps(request(row, k, ce), allow_nan=False) + "\n")
            stream.flush()
            if (i + 1) % 40 == 0 or i + 1 == len(rows):
                update("collecting", fold=name, queries_done=i + 1, fold_queries=len(rows))
    profile = device_profile(torch, "cuda")
    del ce
    gc.collect()
    torch.cuda.empty_cache()
    return profile


def duration_matrix(root, names, expected_ids):
    entries = [r for name in names for r in read_rows(root / f"{name}.jsonl")]
    mapping = {(r["query_id"], r["k"]): r for r in entries}
    expected = {(q, k) for q in expected_ids for k in BUDGETS[1:]}
    if len(mapping) != len(entries) or set(mapping) != expected:
        raise ValueError("cost trace partition/coverage mismatch")
    times = np.array([[0] + [mapping[q, k]["seconds"] for k in BUDGETS[1:]] for q in expected_ids])
    if not np.isfinite(times).all() or (times[:, 1:] <= 0).any():
        raise ValueError("nonpositive/nonfinite measured GPU cost")
    return times, mapping


def freeze(root, plan, inner_rows, outer_rows, records, texts, gain_model, old_fit):
    by_id = {r["query_id"]: r for r in inner_rows}
    ids = plan["router_fit_ids"]
    if len(inner_rows) != len(ids) or set(by_id) != set(ids):
        raise ValueError("train OOF coverage mismatch")

    def length(row):
        return length_features(
            records[row["query_id"]].query_ko, [texts[d] for d in row["rankings"]["fast"][:100]]
        )

    costs, _ = duration_matrix(root, [f"inner{i}" for i in range(4)], ids)
    features = [length(by_id[q]) for q in ids]
    model = fit_cost_model(features, costs)
    predicted = predict_costs(model, features)
    means = np.maximum.accumulate(costs.mean(axis=0))
    static = np.tile(means, (len(ids), 1))
    gains = predict_gains(gain_model, [by_id[q]["features"] for q in ids])
    targets, penalties, choices = {}, {}, {}
    outer_costs = predict_costs(model, [length(r) for r in outer_rows])
    outer_gains = predict_gains(gain_model, [r["features"] for r in outer_rows])
    for cap in (25, 50):
        key = str(cap)
        targets[key] = float(costs[:, BUDGETS.index(cap)].mean())
        for kind, matrix in (("length", predicted), ("static", static)):
            arm = f"{kind}_{cap}"
            penalty = calibrate_cost(gains, matrix, targets[key])
            penalties[arm] = penalty
            evaluation_costs = (
                outer_costs if kind == "length" else np.tile(means, (len(outer_rows), 1))
            )
            choices[arm] = choose_cost(outer_gains, evaluation_costs, penalty).tolist()
        choices[f"nc2_pairs_{cap}"] = old_fit["choices"][f"full_{cap}"]
    write_new(
        root / "policies.json",
        {
            "gain_model": gain_model,
            "cost_model": model,
            "static_mean_seconds": means.tolist(),
            "targets_seconds": targets,
            "penalties": penalties,
            "outer_ids": plan["outer_ids"],
            "choices": choices,
            "new_outer_costs_read": False,
            "fit_queries": len(ids),
            "train_in_sample_cost_mae_seconds": np.abs(predicted[:, 1:] - costs[:, 1:])
            .mean(axis=0)
            .tolist(),
        },
    )


def evaluate(root, plan, rows, records, texts):
    frozen = json.loads((root / "policies.json").read_text())
    ids = plan["outer_ids"]
    if frozen["outer_ids"] != ids or frozen["new_outer_costs_read"]:
        raise ValueError("frozen policy scope mismatch")
    costs, trace = duration_matrix(root, ["outer"], ids)
    quality, r10, r100, exact, max_diff = [], [], [], 0, 0.0
    for row in rows:
        q = row["query_id"]
        fast = row["rankings"]["fast"]
        old = {d: row["ce_logits"][str(d)] for d in fast[:100]}
        rankings = [fast]
        for k in BUDGETS[1:]:
            saved = trace[q, k]
            fresh = selective_fusion(fast, dict(zip(fast[:k], saved["logits"], strict=True)), k)
            if fresh != saved["ranking"]:
                raise ValueError("fresh trace rank/logit disagreement")
            exact += fresh == prefix_fusion(fast, old, k)
            max_diff = max(
                max_diff,
                max(abs(v - old[d]) for d, v in zip(fast[:k], saved["logits"], strict=True)),
            )
            rankings.append(fresh)
        gold = set(records[q].gold_docs_final_global)
        quality.append([ndcg_at_k(r, gold, 10) for r in rankings])
        r10.append([recall_at_k(r, gold, 10) for r in rankings])
        r100.append([recall_at_k(r, gold, 100) for r in rankings])
    quality, r10, r100 = np.array(quality), np.array(r10), np.array(r100)
    choices = frozen["choices"] | {f"fixed_{k}": [j] * len(ids) for j, k in enumerate(BUDGETS)}
    ix = np.arange(len(ids))
    values, times, arms = {}, {}, {}
    for arm, choice in choices.items():
        choice = np.asarray(choice)
        values[arm], times[arm] = quality[ix, choice], costs[ix, choice]
        cap = arm.rsplit("_", 1)[1]
        target = frozen["targets_seconds"].get(cap) if not arm.startswith("fixed") else None
        arms[arm] = {
            "ndcg_at_10": float(values[arm].mean()),
            "recall_at_10": float(r10[ix, choice].mean()),
            "recall_at_100": float(r100[ix, choice].mean()),
            "mean_ce_pairs": float(np.array(BUDGETS)[choice].mean()),
            "histogram": np.bincount(choice, minlength=5).tolist(),
            "replayed_ce_fusion_latency": latency_summary(times[arm]),
            "training_target_ms": 1000 * target if target is not None else None,
            "realized_budget_drift_ms": 1000 * (times[arm].mean() - target)
            if target is not None
            else None,
        }
        if not arm.startswith("fixed"):
            shuffle = np.random.default_rng(1729).permutation(choice)
            arms[arm]["histogram_random_expectation_ndcg"] = float(
                shuffled_expectation(quality, choice).mean()
            )
            arms[arm]["histogram_random_expectation_ms"] = float(
                1000 * shuffled_expectation(costs, choice).mean()
            )
            arms[arm]["seeded_shuffle_ndcg"] = float(quality[ix, shuffle].mean())
            arms[arm]["seeded_shuffle_mean_ms"] = float(1000 * costs[ix, shuffle].mean())
    groups = [plan["group_of"][str(q)] for q in ids]
    contrasts = {}
    for cap in (25, 50):
        a, b = f"length_{cap}", f"static_{cap}"
        delta, ms = values[a] - values[b], 1000 * (times[a] - times[b])
        contrasts[str(cap)] = {
            "ndcg_delta_length_minus_static": float(delta.mean()),
            "descriptive_group_interval_975": grouped_interval_at(delta, groups, 1729, 2000, 0.975),
            "mean_ms_delta_length_minus_static": float(ms.mean()),
            "descriptive_group_ms_interval_95": grouped_interval_at(ms, groups, 1729, 2000, 0.95),
            "matched_latency": False,
        }
    lengths = [
        length_features(
            records[r["query_id"]].query_ko, [texts[d] for d in r["rankings"]["fast"][:100]]
        )
        for r in rows
    ]
    predicted = predict_costs(frozen["cost_model"], lengths)
    static = np.tile(frozen["static_mean_seconds"], (len(rows), 1))
    errors = {
        name: {
            "per_k_mae_ms": (1000 * np.abs(matrix[:, 1:] - costs[:, 1:]).mean(axis=0)).tolist(),
            "per_k_mean_bias_ms": (1000 * (matrix[:, 1:] - costs[:, 1:]).mean(axis=0)).tolist(),
        }
        for name, matrix in (("length", predicted), ("static", static))
    }
    return {
        "arms": arms,
        "paired_development_comparisons": contrasts,
        "outer_cost_prediction_errors": errors,
        "outer_exact_rank_matches": exact,
        "outer_max_abs_logit_drift": max_diff,
        "train_in_sample_cost_mae_seconds": frozen["train_in_sample_cost_mae_seconds"],
        "training_target_seconds": frozen["targets_seconds"],
    }


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/nc6_latency_cost_v1"))
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/results/nc6_latency_cost_v1.json")
    )
    args = parser.parse_args()
    if args.root.exists() or args.output.exists() or not torch.cuda.is_available():
        parser.error("requires CUDA and new output paths")
    source = source_snapshot(Path.cwd())
    if source["git_dirty"] or torch.get_num_threads() != 1:
        parser.error("commit source/protocol and use frozen CPU thread environment")
    config = NestedConfig.model_validate_json(
        Path("configs/experiments/router_nested_cuda_v1.json").read_text()
    )
    plan = load_plan(config)
    r3 = json.loads(Path(config.r3_config).read_text())
    if r3["pair_max_length"] != 384 or r3["inference_batch_size"] != 64:
        raise ValueError("original CE inference settings changed")
    old_path = Path("artifacts/nc2_budget_v1/fit.json")
    nc2 = json.loads(Path("experiments/results/nc2_budget_v1.json").read_text())
    if sha256_file(old_path) != nc2["fit_sha256"]:
        raise ValueError("frozen gain model changed")
    old_fit = json.loads(old_path.read_text())
    protocol_hash = sha256_file(PROTOCOL)
    write_new(
        args.root / "manifest.json",
        {
            **source,
            "protocol_sha256": protocol_hash,
            "started_at": datetime.now(UTC).isoformat(),
            "nc2_fit_sha256": nc2["fit_sha256"],
            "plan_sha256": config.plan_sha256,
            "cpu_thread_environment": {
                n: os.environ.get(n)
                for n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            },
        },
    )

    def update(state, **kwargs):
        value = {"state": state, "updated_utc": datetime.now(UTC).isoformat(), **kwargs}
        temporary = args.root / "status.tmp"
        temporary.write_text(json.dumps(value) + "\n")
        temporary.replace(args.root / "status.json")
        print(json.dumps(value), flush=True)

    def unchanged():
        if (
            source_snapshot(Path.cwd())["source_snapshot_sha256"]
            != source["source_snapshot_sha256"]
            or sha256_file(PROTOCOL) != protocol_hash
            or sha256_file(old_path) != nc2["fit_sha256"]
        ):
            raise ValueError("source/protocol/gain model drift during run")

    try:
        update("preparing")
        archive = load_archive_records(DEFAULT_ARCHIVE)
        allowed = set(plan["router_fit_ids"]) | set(plan["outer_ids"])
        records = {r.index: r for r in archive if r.index in allowed}
        texts = {d.global_doc_id: d.text for r in archive for d in r.docs_ko}
        del archive
        inner, profiles, inputs = [], {}, {}
        for i in range(4):
            unchanged()
            name = f"inner{i}"
            rows, summary = load_inputs(config, plan, name)
            profiles[name] = collect(
                config, name, rows, summary, records, texts, args.root, torch, update
            )
            inputs[name] = sha256_file(Path(config.root) / name / "summary.json")
            inner.extend(rows)
        unchanged()
        outer, summary = load_inputs(config, plan, "outer")
        freeze(
            args.root,
            plan,
            inner,
            outer,
            records,
            texts,
            old_fit["models"]["full"],
            old_fit,
        )
        policy_hash = sha256_file(args.root / "policies.json")
        update("policies_frozen", policy_sha256=policy_hash)
        profiles["outer"] = collect(
            config, "outer", outer, summary, records, texts, args.root, torch, update
        )
        unchanged()
        if sha256_file(args.root / "policies.json") != policy_hash:
            raise ValueError("policies changed during outer collection")
        inputs["outer"] = sha256_file(Path(config.root) / "outer/summary.json")
        result = {
            "stage": "NC6_LATENCY_AWARE_COST_PILOT",
            "scope": "historically observed N1 train development; cost trace replay",
            "source_commit": source["git_commit"],
            "source_snapshot_sha256": source["source_snapshot_sha256"],
            "protocol_sha256": protocol_hash,
            "nc2_fit_sha256": nc2["fit_sha256"],
            "manifest_sha256": sha256_file(args.root / "manifest.json"),
            "policy_sha256": policy_hash,
            "trace_sha256": {n: sha256_file(args.root / f"{n}.jsonl") for n in profiles},
            "input_summary_sha256": inputs,
            "hardware_by_fold": profiles,
            "tokenizer_model_id": MINILM.model_id,
            "tokenizer_revision": MINILM.revision,
            "max_length": 384,
            "batch_size": 64,
            "alpha": 0.25,
            "seed": 1729,
            "train_queries": 1650,
            "outer_queries": 408,
            "timed_gpu_operations": 8232,
            "live_adaptive_latency_measured": False,
            "feature_router_time_included": False,
            "validation_test_transfer_inference": False,
            "new_encoder_ce_training": False,
            "finished_at": datetime.now(UTC).isoformat(),
            **evaluate(args.root, plan, outer, records, texts),
        }
        write_new(args.output, result)
        update("finished", gpu_operations=8232)
    except BaseException as e:
        update("failed", error=str(e))
        raise


if __name__ == "__main__":
    main()
