"""Sequential GPU full-schedule quota ablation; verify support before training, export all seeds."""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, normalize
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.pilot import read_rows
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.training.contrastive import FinetuneConfig, build_examples, internal_dev_groups

ROOT = Path("artifacts/nc_full_quota_v1")
PROTOCOL = Path("docs/nc_full_quota_ablation_protocol.md")
SEEDS = (1729, 1730, 1731)


def baseline(seed):
    return Path("artifacts/cuda_20261201") / (
        "r2b_full_v1" if seed == 1729 else f"robustness/seed{seed}/r2b"
    )


def configurations():
    return {
        seed: Path(f"configs/experiments/nc_full_quota_v1/no_quota_seed{seed}.json")
        for seed in SEEDS
    }


def verify_config_pair(control, candidate):
    a, b = control.model_dump(), candidate.model_dump()
    differences = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
    if differences != {"sibling_negatives": (2, 0), "rank_negatives": (5, 7)}:
        raise ValueError("ablation changed more than explicit negative allocation")
    if (
        candidate.device != "cuda"
        or candidate.max_epochs != 3
        or candidate.stop_after_epoch is not None
    ):
        raise ValueError("full CUDA3-epoch schedule required")


def preflight(configs):
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    records = {r.index: r for r in load_archive_records(DEFAULT_ARCHIVE)}
    keys = {d.global_doc_id: normalize(d.text) for r in records.values() for d in r.docs_ko}
    lexical = Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl")
    expected = json.loads(Path("artifacts/router_nested_cuda_v1/inner0/summary.json").read_text())[
        "lexical_sha256"
    ]
    if sha256_file(lexical) != expected:
        raise ValueError("training lexical cache changed")
    ranking = {r["query_id"]: [h[0] for h in r["hits"]] for r in read_rows(lexical)}
    output = {}
    for seed, path in configs.items():
        previous = json.loads((baseline(seed) / "summary.json").read_text())
        a = FinetuneConfig.model_validate(previous["config"])
        b = FinetuneConfig.model_validate_json(path.read_text())
        verify_config_pair(a, b)
        checkpoint = (
            baseline(seed) / f"checkpoint_epoch{previous['selected_epoch']}" / "model.safetensors"
        )
        if sha256_file(checkpoint) != previous["selected_checkpoint_sha256"]:
            raise ValueError("baseline checkpoint drift")
        held = internal_dev_groups(split.groups["train"], seed, b.internal_dev_modulus)
        fit = sorted(set(split.query_ids("train")) - held)
        if len(fit) != previous["fit_query_count"]:
            raise ValueError("baseline training support changed")
        query = {q: records[q].query_ko for q in fit}
        gold = {q: set(records[q].gold_docs_final_global) for q in fit}
        siblings = {q: [d.global_doc_id for d in records[q].docs_ko] for q in fit}
        epochs = {}
        for epoch in (1, 2, 3):
            examples = [
                build_examples(query, gold, siblings, ranking, keys, c, epoch) for c in (a, b)
            ]
            support = [[(e.query_id, e.positive) for e in arm] for arm in examples]
            if support[0] != support[1] or any(
                len(e.negatives) != 7 for arm in examples for e in arm
            ):
                raise ValueError("unmatched example support or negative count")
            if len(examples[0]) != previous["epochs"][epoch]["examples"]:
                raise ValueError("baseline example counts changed")
            epochs[str(epoch)] = {
                "examples_per_arm": len(examples[0]),
                "negatives_per_example": 7,
                "source_record_sibling_negative_exposures": [
                    sum(d in siblings[e.query_id] for e in arm for d in e.negatives)
                    for arm in examples
                ],
            }
        output[str(seed)] = {
            "fit_queries": len(fit),
            "epochs": epochs,
            "baseline_summary_sha256": sha256_file(baseline(seed) / "summary.json"),
            "baseline_per_query_sha256": sha256_file(baseline(seed) / "validation_per_query.jsonl"),
        }
    return {"lexical_sha256": expected, "seeds": output}


def export(support):
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    group = {q: str(min(g)) for g in split.groups["validation"] for q in g}
    results = {}
    for seed in SEEDS:
        trial = ROOT / f"seed{seed}"
        for name, field in (
            ("summary.json", "baseline_summary_sha256"),
            ("validation_per_query.jsonl", "baseline_per_query_sha256"),
        ):
            if sha256_file(baseline(seed) / name) != support["seeds"][str(seed)][field]:
                raise ValueError("baseline changed during queue")
        a = {r["query_id"]: r for r in read_rows(baseline(seed) / "validation_per_query.jsonl")}
        b = {r["query_id"]: r for r in read_rows(trial / "validation_per_query.jsonl")}
        if set(a) != set(group) or set(b) != set(group):
            raise ValueError("validation coverage mismatch")
        ids = sorted(group)
        labels = [group[q] for q in ids]
        metrics = {}
        for arm, level in (("e5_ft_hybrid", 1 - 0.05 / 3), ("e5_ft_dense", 0.95)):
            av = [a[q][arm]["ndcg_at_10"] for q in ids]
            bv = [b[q][arm]["ndcg_at_10"] for q in ids]
            delta = [y - x for x, y in zip(av, bv, strict=True)]
            metrics[arm] = {
                "baseline": sum(av) / len(av),
                "no_explicit_quota": sum(bv) / len(bv),
                "delta": sum(delta) / len(delta),
                "interval_level": level,
                "interval": grouped_interval_at(delta, labels, seed, 2000, level),
            }
        results[str(seed)] = {
            "metrics": metrics,
            "summary_sha256": sha256_file(trial / "summary.json"),
        }
    result = {
        "stage": "NC_FULL_QUOTA_ABLATION",
        "scope": (
            "reused validation development; explicit quota policy, not total sibling exclusion"
        ),
        "seeds": results,
        "preflight": support,
        "protocol_sha256": sha256_file(PROTOCOL),
    }
    with Path("experiments/results/nc_full_quota_v1.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


def main():
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        raise ValueError("commit source/config/protocol before running")
    configs = configurations()
    hashes = {str(p): sha256_file(p) for p in [PROTOCOL, Path(__file__), *configs.values()]}
    ROOT.mkdir(parents=True, exist_ok=False)
    state = {
        "state": "preflight",
        "git_commit": source["git_commit"],
        "source_snapshot_sha256": source["source_snapshot_sha256"],
        "jobs": [],
    }

    def save():
        state["updated_utc"] = datetime.now(UTC).isoformat()
        p = ROOT / "status.tmp"
        p.write_text(json.dumps(state, indent=2) + "\n")
        p.replace(ROOT / "status.json")

    save()
    try:
        support = preflight(configs)
        (ROOT / "preflight.json").write_text(json.dumps(support, indent=2) + "\n")
        env = os.environ.copy()
        env.update(
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        for seed, path in configs.items():
            if source_snapshot(Path.cwd())["source_snapshot_sha256"] != source[
                "source_snapshot_sha256"
            ] or any(sha256_file(Path(p)) != h for p, h in hashes.items()):
                raise ValueError("source/config/protocol drift")
            state.update(state="running", current_seed=seed)
            save()
            job = {"seed": seed, "state": "running"}
            state["jobs"].append(job)
            save()
            with (ROOT / f"seed{seed}.log").open("x") as log:
                run = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "temporalproof.evaluation.dense_finetune",
                        "--config",
                        str(path),
                        "--output-dir",
                        str(ROOT / f"seed{seed}"),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            job.update(
                state="finished" if run.returncode == 0 else "failed", returncode=run.returncode
            )
            save()
            if run.returncode:
                raise RuntimeError(f"seed{seed} failed; see retained log")
        export(support)
        state["state"] = "finished"
        save()
    except BaseException as e:
        state.update(state="failed", error=str(e))
        save()
        raise


if __name__ == "__main__":
    main()
