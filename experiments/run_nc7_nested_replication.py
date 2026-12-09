"""NC7: ten sequential fresh nested model pairs, four-hour cap, frozen budget policies."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.data.splits import normalize
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.nested_budget import evaluate, fit_models, pooled_summary
from temporalproof.evaluation.nested_fold import training_examples
from temporalproof.evaluation.pilot import read_rows
from temporalproof.training.contrastive import FinetuneConfig
from temporalproof.training.nested_plan import NestedConfig, load_plan

ROOT = Path("artifacts/nc7_nested_replication_v1")
PROTOCOL = Path("docs/nc7_nested_replication_protocol.md")
LIMIT_SECONDS = 4 * 3600


def configurations():
    return [Path(f"configs/experiments/nc7_nested_replication_v1/outer{i}.json") for i in (1, 2)]


def lexical_source():
    root = Path("artifacts/router_nested_cuda_v1/prepare")
    pinned = json.loads(Path("experiments/results/router_nested_cuda_v1/manifest.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    if (
        sha256_file(root / "summary.json") != pinned["upstream_summary_sha256"]["prepare"]
        or sha256_file(root / "lexical.jsonl") != summary["lexical_sha256"]
    ):
        raise ValueError("original train lexical cache changed")
    return root, summary


def preflight(configs):
    source, lexical = lexical_source()
    cache = {r["query_id"]: r for r in read_rows(source / "lexical.jsonl")}
    from temporalproof.retrieval.bm25 import Hit

    ranks = {q: [Hit(int(d), float(s)) for d, s in r["hits"]] for q, r in cache.items()}
    records = {r.index: r for r in load_archive_records(DEFAULT_ARCHIVE)}
    keys = {d.global_doc_id: normalize(d.text) for r in records.values() for d in r.docs_ko}
    previous = Path("artifacts/router_nested_cuda_v1/inner0")
    old = json.loads((previous / "summary.json").read_text())
    pinned = json.loads(Path("experiments/results/router_nested_cuda_v1/manifest.json").read_text())
    if sha256_file(previous / "summary.json") != pinned["upstream_summary_sha256"]["inner0"]:
        raise ValueError("runtime reference summary changed")
    examples = old["r2b_epochs"][0]["examples"]
    seconds_per_example = (
        sum(x["seconds"] for x in old["r2b_epochs"]) + sum(x["seconds"] for x in old["r3_epochs"])
    ) / examples
    outcomes = read_rows(previous / "outcomes.jsonl")
    if sha256_file(previous / "outcomes.jsonl") != old["outcomes_sha256"]:
        raise ValueError("runtime scoring reference changed")
    seconds_per_score = sum(sum(r["cost_seconds"].values()) for r in outcomes) / len(outcomes)
    outer_ids, outer_groups = set(), set()
    jobs = []
    for config in configs:
        plan = load_plan(config)
        r2 = FinetuneConfig.model_validate_json(Path(config.r2b_config).read_text())
        if r2.exclude_record_siblings or r2.max_epochs != 3 or r2.stop_after_epoch is not None:
            raise ValueError("NC7 requires original full final-epoch N1 training")
        new_groups = {plan["group_of"][str(q)] for q in plan["outer_ids"]}
        if outer_ids & set(plan["outer_ids"]) or outer_groups & new_groups:
            raise ValueError("new outer blocks overlap")
        outer_ids.update(plan["outer_ids"])
        outer_groups.update(new_groups)
        if set(ranks) != set(plan["train_ids"]):
            raise ValueError("lexical cache is not exactly the train query partition")
        for fold in plan["folds"]:
            examples, gold = training_examples(records, fold["fit_ids"], ranks, keys, r2, 1)
            if set(gold) != set(fold["fit_ids"]) or any(len(e.negatives) != 7 for e in examples):
                raise ValueError("fit-only target or full-width preflight failure")
            estimate = (
                len(examples) * seconds_per_example
                + len(fold["score_ids"]) * seconds_per_score
                + 90
            )
            jobs.append(
                {
                    "outer_fold": config.outer_fold_index,
                    "job": fold["name"],
                    "fit_queries": len(fold["fit_ids"]),
                    "score_queries": len(fold["score_ids"]),
                    "training_examples": len(examples),
                    "estimated_seconds": estimate,
                }
            )
    return {
        "scope": "train-only support/resource plan; no new model outcomes",
        "lexical_sha256": lexical["lexical_sha256"],
        "jobs": jobs,
        "estimated_seconds": sum(j["estimated_seconds"] for j in jobs),
        "outer_queries": len(outer_ids),
        "outer_groups": len(outer_groups),
        "reference_neural_seconds_per_example": seconds_per_example,
        "reference_added_scoring_seconds_per_query": seconds_per_score,
        "fixed_setup_buffer_per_job_seconds": 90,
        "maximum_worker_seconds": LIMIT_SECONDS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", type=Path)
    args = parser.parse_args()
    paths = configurations()
    configs = [NestedConfig.model_validate_json(p.read_text()) for p in paths]
    if args.preflight_only:
        if args.preflight_only.exists():
            parser.error("preflight output exists")
        data = preflight(configs)
        args.preflight_only.parent.mkdir(parents=True, exist_ok=True)
        args.preflight_only.write_text(json.dumps(data, indent=2) + "\n")
        print(json.dumps(data, indent=2))
        return
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        parser.error("commit source/protocol/configs/plans before launch")
    pinned_paths = [
        PROTOCOL,
        Path(__file__),
        Path("experiments/results/nc7_resource_plan_v1.json"),
        *paths,
        *[Path(c.plan) for c in configs],
    ]
    hashes = {str(p): sha256_file(p) for p in pinned_paths}
    ROOT.mkdir(parents=True, exist_ok=False)
    state = {
        "state": "preflight",
        "source_commit": source["git_commit"],
        "source_snapshot_sha256": source["source_snapshot_sha256"],
        "jobs": [],
    }
    started = time.monotonic()

    def save():
        state["updated_utc"] = datetime.now(UTC).isoformat()
        state["elapsed_seconds"] = time.monotonic() - started
        temporary = ROOT / "status.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(ROOT / "status.json")

    def unchanged():
        if source_snapshot(Path.cwd())["source_snapshot_sha256"] != source[
            "source_snapshot_sha256"
        ] or any(sha256_file(Path(p)) != digest for p, digest in hashes.items()):
            raise ValueError("source/protocol/config/plan drift during queue")
        lexical_source()

    save()
    try:
        resource = preflight(configs)
        frozen_resource = json.loads(
            Path("experiments/results/nc7_resource_plan_v1.json").read_text()
        )
        if resource != frozen_resource["resource_plan"]:
            raise ValueError("resource/support audit differs from committed plan")
        (ROOT / "preflight.json").write_text(json.dumps(resource, indent=2) + "\n")
        state["estimated_total_seconds"] = resource["estimated_seconds"]
        save()
        env = os.environ.copy()
        env.update(
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        for path, config in zip(paths, configs, strict=True):
            plan = load_plan(config)
            root = Path(config.root)
            (root / "prepare").mkdir(parents=True, exist_ok=False)
            old, metadata = lexical_source()
            shutil.copyfile(old / "lexical.jsonl", root / "prepare/lexical.jsonl")
            (root / "prepare/summary.json").write_text(
                json.dumps(
                    {
                        "stage": "NC7_REUSED_TRAIN_LEXICAL",
                        "plan_sha256": config.plan_sha256,
                        "lexical_sha256": metadata["lexical_sha256"],
                        "labels_used": False,
                        "original_summary_sha256": sha256_file(old / "summary.json"),
                    },
                    indent=2,
                )
                + "\n"
            )
            frozen_model_sha = None
            for fold in plan["folds"]:
                unchanged()
                name = fold["name"]
                if name == "outer":
                    fit = fit_models(config)
                    frozen_model_sha = fit["models_sha256"]
                    (root / "budget_fit/summary.json").write_text(json.dumps(fit, indent=2) + "\n")
                remaining = LIMIT_SECONDS - (time.monotonic() - started)
                if remaining < 60:
                    raise subprocess.TimeoutExpired("NC7 worker budget", LIMIT_SECONDS)
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "temporalproof.evaluation.nested_fold",
                    "--config",
                    str(path),
                    "--job",
                    name,
                    "--output-dir",
                    str(root / name),
                ]
                if name == "outer":
                    command.extend(["--budget-model", str(root / "budget_fit/models.json")])
                job = {
                    "outer_fold": config.outer_fold_index,
                    "job": name,
                    "state": "running",
                    "started_utc": datetime.now(UTC).isoformat(),
                }
                state["jobs"].append(job)
                state.update(
                    state="running", current_outer=config.outer_fold_index, current_job=name
                )
                save()
                with (ROOT / f"outer{config.outer_fold_index}_{name}.log").open("x") as log:
                    completed = subprocess.run(
                        command, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=remaining
                    )
                job.update(
                    state="finished" if not completed.returncode else "failed",
                    returncode=completed.returncode,
                    finished_utc=datetime.now(UTC).isoformat(),
                )
                save()
                if completed.returncode:
                    raise RuntimeError(f"outer{config.outer_fold_index}/{name} failed")
                unchanged()
                summary = json.loads((root / name / "summary.json").read_text())
                if summary["source_snapshot_sha256"] != source["source_snapshot_sha256"]:
                    raise ValueError("child used a different source snapshot")
                if (
                    name == "outer"
                    and sha256_file(root / "budget_fit/models.json") != frozen_model_sha
                ):
                    raise ValueError("budget models changed during outer neural fit")
            evaluate(config)
        unchanged()
        result = pooled_summary(configs)
        result.update(
            source_commit=source["git_commit"],
            source_snapshot_sha256=source["source_snapshot_sha256"],
            protocol_sha256=sha256_file(PROTOCOL),
            preflight=resource,
            completed_utc=datetime.now(UTC).isoformat(),
            artifact_sha256={
                str(p.relative_to(ROOT)): sha256_file(p)
                for p in ROOT.rglob("*.json")
                if p.name not in ("status.json", "status.tmp")
            },
        )
        output = Path("experiments/results/nc7_nested_replication_v1.json")
        with output.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        report = Path("docs/nc7_nested_replication_results.md")
        lines = [
            "# NC7 — completed nested replication",
            "",
            (
                f"Completed {result['completed_utc']}; queries{result['queries']}, "
                f"groups{result['groups']}. Models/protocol frozen before fitting."
            ),
            "",
            (
                "Reused development; conditional CIs, not independent confirmation. "
                "Cached prefix quality; no selective-K latency."
            ),
            "",
            "| Contrast | Delta nDCG10 | 98.75% interval |",
            "|---|---:|---|",
        ]
        for name, value in result["primary_pooled_development"].items():
            lo, hi = value["conditional_group_interval"]
            lines.append(f"|{name}|{value['delta']:+.6f}|[{lo:+.6f},{hi:+.6f}]|")
        lines.extend(
            [
                "",
                (
                    "Actual pair budgets may differ. Inspect per-fold heterogeneity, controls "
                    "and feature ablations in the aggregate JSON before claiming an advantage."
                ),
                "",
                (
                    "Artifacts: experiments/results/nc7_nested_replication_v1.json; "
                    "protocol: docs/nc7_nested_replication_protocol.md."
                ),
            ]
        )
        with report.open("x") as f:
            f.write("\n".join(lines) + "\n")
        state["state"] = "finished"
        save()
    except subprocess.TimeoutExpired as e:
        state.update(state="budget_exhausted", error=str(e), complete_pooled_result=False)
        if state["jobs"] and state["jobs"][-1]["state"] == "running":
            state["jobs"][-1]["state"] = "timed_out"
        save()
        raise
    except BaseException as e:
        state.update(state="failed", error=str(e))
        save()
        raise


if __name__ == "__main__":
    main()
