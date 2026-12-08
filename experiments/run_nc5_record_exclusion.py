"""Audit common support and launch sequential CUDA source-record exclusion ablations."""

import argparse
import hashlib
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
from temporalproof.training.contrastive import (
    FinetuneConfig,
    batch_layout,
    build_examples,
    internal_dev_groups,
    make_batches,
)

ROOT = Path("artifacts/nc5_record_exclusion_v1")
PROTOCOL = Path("docs/nc5_record_exclusion_protocol.md")
SEEDS = (1729, 1730, 1731)


def control_root(seed, arm):
    if arm == "no_quota":
        return Path(f"artifacts/nc_full_quota_v1/seed{seed}")
    if arm != "A0":
        raise ValueError("unsupported control")
    return Path("artifacts/cuda_20261201") / (
        "r2b_full_v1" if seed == 1729 else f"robustness/seed{seed}/r2b"
    )


def configurations():
    return {
        seed: Path(f"configs/experiments/nc5_record_exclusion_v1/seed{seed}.json") for seed in SEEDS
    }


def verify_config_pair(control, strict):
    a, b = control.model_dump(), strict.model_dump()
    differences = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
    expected = {
        "sibling_negatives": (2, 0),
        "rank_negatives": (5, 7),
        "exclude_record_siblings": (False, True),
    }
    if (
        differences != expected
        or strict.device != "cuda"
        or strict.max_epochs != 3
        or strict.stop_after_epoch is not None
    ):
        raise ValueError("strict arm changes more than the frozen exclusion procedure")


def exposure(examples, gold, siblings, keys, config, epoch):
    explicit = sum(
        keys[d] in {keys[s] for s in siblings[e.query_id]} for e in examples for d in e.negatives
    )
    live = masked = effective = 0
    batches = make_batches(examples, config.batch_size, config.seed, epoch)
    sibling_keys = {q: {keys[d] for d in ds} for q, ds in siblings.items()}
    for batch in batches:
        passages, _, masks = batch_layout(
            batch, gold, keys, siblings if config.exclude_record_siblings else None
        )
        for i, example in enumerate(batch):
            for j, d in enumerate(passages):
                if j == i:
                    continue
                effective += not masks[i][j]
                if keys[d] in sibling_keys[example.query_id]:
                    live += not masks[i][j]
                    masked += masks[i][j]
    return {
        "examples": len(examples),
        "batches": len(batches),
        "mined_sibling_or_alias_exposures": explicit,
        "unmasked_sibling_or_alias_columns": live,
        "masked_sibling_or_alias_columns": masked,
        "effective_unmasked_negative_columns": effective,
    }


def preflight(configs):
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    records = {r.index: r for r in load_archive_records(DEFAULT_ARCHIVE)}
    keys = {d.global_doc_id: normalize(d.text) for r in records.values() for d in r.docs_ko}
    prepared = Path("artifacts/router_nested_cuda_v1/prepare")
    manifest = json.loads(
        Path("experiments/results/router_nested_cuda_v1/manifest.json").read_text()
    )
    summary = json.loads((prepared / "summary.json").read_text())
    if (
        sha256_file(prepared / "summary.json") != manifest["upstream_summary_sha256"]["prepare"]
        or sha256_file(prepared / "lexical.jsonl") != summary["lexical_sha256"]
    ):
        raise ValueError("pinned training lexical input changed")
    rankings = {
        r["query_id"]: [h[0] for h in r["hits"]] for r in read_rows(prepared / "lexical.jsonl")
    }
    if set(rankings) != set(split.query_ids("train")):
        raise ValueError("lexical cache is not exactly train-only")
    quota = json.loads(Path("experiments/results/nc_full_quota_v1.json").read_text())
    result = {}
    for seed, path in configs.items():
        summaries, hashes = {}, {}
        for arm in ("A0", "no_quota"):
            root = control_root(seed, arm)
            expected = (
                quota["preflight"]["seeds"][str(seed)]["baseline_summary_sha256"]
                if arm == "A0"
                else quota["seeds"][str(seed)]["summary_sha256"]
            )
            if sha256_file(root / "summary.json") != expected:
                raise ValueError("control summary differs from committed evidence")
            s = json.loads((root / "summary.json").read_text())
            if (
                sha256_file(root / f"checkpoint_epoch{s['selected_epoch']}/model.safetensors")
                != s["selected_checkpoint_sha256"]
            ):
                raise ValueError("control checkpoint changed")
            summaries[arm] = s
            hashes[arm] = {
                "summary_sha256": expected,
                "per_query_sha256": sha256_file(root / "validation_per_query.jsonl"),
            }
        strict = FinetuneConfig.model_validate_json(path.read_text())
        control = FinetuneConfig.model_validate(summaries["A0"]["config"])
        no_quota = FinetuneConfig.model_validate(summaries["no_quota"]["config"])
        verify_config_pair(control, strict)
        if no_quota.model_dump() | {"exclude_record_siblings": True} != strict.model_dump():
            raise ValueError("no-quota settings differ from strict beyond exclusion")
        held = internal_dev_groups(split.groups["train"], seed, strict.internal_dev_modulus)
        fit = sorted(set(split.query_ids("train")) - held)
        queries = {q: records[q].query_ko for q in fit}
        gold = {q: set(records[q].gold_docs_final_global) for q in fit}
        siblings = {q: [d.global_doc_id for d in records[q].docs_ko] for q in fit}
        epochs = {}
        for epoch in (1, 2, 3):
            support, counts = None, {}
            for arm, c in (("A0", control), ("no_quota", no_quota), ("strict", strict)):
                examples = build_examples(queries, gold, siblings, rankings, keys, c, epoch)
                current = [(e.query_id, e.positive) for e in examples]
                if support is None:
                    support = current
                if current != support or any(len(e.negatives) != 7 for e in examples):
                    raise ValueError("common support/negative count failure; do not train")
                if arm != "strict" and len(examples) != summaries[arm]["epochs"][epoch]["examples"]:
                    raise ValueError("control example support changed")
                counts[arm] = exposure(examples, gold, siblings, keys, c, epoch)
            if (
                counts["strict"]["mined_sibling_or_alias_exposures"]
                or counts["strict"]["unmasked_sibling_or_alias_columns"]
            ):
                raise ValueError("strict exclusion left a forbidden negative role")
            epochs[str(epoch)] = {
                "support_sha256": hashlib.sha256(json.dumps(support).encode()).hexdigest(),
                "arms": counts,
            }
        result[str(seed)] = {"fit_queries": len(fit), "epochs": epochs, "controls": hashes}
        print(f"Preflight seed{seed}: common support and zero strict exposure verified", flush=True)
    return {
        "scope": "train-only support/negative role audit; no validation outcomes used",
        "lexical_sha256": summary["lexical_sha256"],
        "seeds": result,
    }


def export(support, source):
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    groups = {q: str(min(g)) for g in split.groups["validation"] for q in g}
    ids = sorted(groups)
    labels = [groups[q] for q in ids]
    results = {}
    for seed in SEEDS:
        trial = ROOT / f"seed{seed}"
        summary = json.loads((trial / "summary.json").read_text())
        cfg = FinetuneConfig.model_validate_json(configurations()[seed].read_text())
        if (
            summary["config"] != cfg.model_dump()
            or summary["source_snapshot_sha256"] != source["source_snapshot_sha256"]
            or len(summary["epochs"]) != 4
            or sha256_file(trial / f"checkpoint_epoch{summary['selected_epoch']}/model.safetensors")
            != summary["selected_checkpoint_sha256"]
        ):
            raise ValueError("strict completed run provenance mismatch")
        candidate = {r["query_id"]: r for r in read_rows(trial / "validation_per_query.jsonl")}
        contrasts = {}
        for control in ("A0", "no_quota"):
            root = control_root(seed, control)
            hashes = support["seeds"][str(seed)]["controls"][control]
            for name, key in (
                ("summary.json", "summary_sha256"),
                ("validation_per_query.jsonl", "per_query_sha256"),
            ):
                if sha256_file(root / name) != hashes[key]:
                    raise ValueError("control changed during GPU queue")
            previous = json.loads((root / "summary.json").read_text())
            baseline = {r["query_id"]: r for r in read_rows(root / "validation_per_query.jsonl")}
            if set(candidate) != set(ids) or set(baseline) != set(ids):
                raise ValueError("paired validation coverage mismatch")
            metrics = {}
            for arm in ("e5_ft_hybrid", "e5_ft_dense"):
                a = [baseline[q][arm]["ndcg_at_10"] for q in ids]
                b = [candidate[q][arm]["ndcg_at_10"] for q in ids]
                delta = [y - x for x, y in zip(a, b, strict=True)]
                level = 1 - 0.05 / 3 if control == "A0" and arm == "e5_ft_hybrid" else 0.95
                metrics[arm] = {
                    "control": sum(a) / len(a),
                    "strict": sum(b) / len(b),
                    "delta": sum(delta) / len(delta),
                    "interval_level": level,
                    "interval": grouped_interval_at(delta, labels, seed, 2000, level),
                    "gains_regressions_unchanged": [
                        sum(d > 1e-12 for d in delta),
                        sum(d < -1e-12 for d in delta),
                        sum(abs(d) <= 1e-12 for d in delta),
                    ],
                    "strict_recall_means": {
                        m: sum(candidate[q][arm][m] for q in ids) / len(ids)
                        for m in candidate[ids[0]][arm]
                        if m != "ndcg_at_10"
                    },
                }
            contrasts[control] = {"selected_epoch": previous["selected_epoch"], "metrics": metrics}
        results[str(seed)] = {
            "selected_epoch": summary["selected_epoch"],
            "controls": contrasts,
            "summary_sha256": sha256_file(trial / "summary.json"),
            "per_query_sha256": sha256_file(trial / "validation_per_query.jsonl"),
        }
    output = Path("experiments/results/nc5_record_exclusion_v1.json")
    with output.open("x") as f:
        json.dump(
            {
                "stage": "NC5_COMPLETE_RECORD_NEGATIVE_EXCLUSION",
                "scope": "reused validation development; record proxy, not temporal ability",
                "source_commit": source["git_commit"],
                "source_snapshot_sha256": source["source_snapshot_sha256"],
                "protocol_sha256": sha256_file(PROTOCOL),
                "preflight": support,
                "seeds": results,
            },
            f,
            indent=2,
        )
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preflight-only", type=Path, help="write train-only audit, do not start GPU"
    )
    args = parser.parse_args()
    configs = configurations()
    if args.preflight_only:
        if args.preflight_only.exists():
            parser.error("preflight output exists")
        support = preflight(configs)
        args.preflight_only.parent.mkdir(parents=True, exist_ok=True)
        args.preflight_only.write_text(json.dumps(support, indent=2) + "\n")
        return
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        raise ValueError("commit source/config/protocol before running")
    hashes = {str(p): sha256_file(p) for p in (PROTOCOL, Path(__file__), *configs.values())}
    ROOT.mkdir(parents=True, exist_ok=False)
    state = {"state": "preflight", "git_commit": source["git_commit"], "jobs": []}

    def save():
        state["updated_utc"] = datetime.now(UTC).isoformat()
        path = ROOT / "status.tmp"
        path.write_text(json.dumps(state, indent=2) + "\n")
        path.replace(ROOT / "status.json")

    def unchanged():
        if source_snapshot(Path.cwd())["source_snapshot_sha256"] != source[
            "source_snapshot_sha256"
        ] or any(sha256_file(Path(p)) != h for p, h in hashes.items()):
            raise ValueError("source/config/protocol drift during queue")

    save()
    try:
        support = preflight(configs)
        frozen_audit = json.loads(
            Path("experiments/results/nc5_record_exclusion_preflight_v1.json").read_text()
        )
        if support != frozen_audit["preflight"]:
            raise ValueError("common-support audit differs from committed preflight")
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
            unchanged()
            job = {"seed": seed, "state": "running"}
            state["jobs"].append(job)
            state.update(state="running", current_seed=seed)
            save()
            with (ROOT / f"seed{seed}.log").open("x") as log:
                completed = subprocess.run(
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
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            job.update(
                state="finished" if not completed.returncode else "failed",
                returncode=completed.returncode,
            )
            save()
            if completed.returncode:
                raise RuntimeError(f"seed{seed} failed; see retained log")
        unchanged()
        export(support, source)
        state["state"] = "finished"
        save()
    except BaseException as e:
        state.update(state="failed", error=str(e))
        save()
        raise


if __name__ == "__main__":
    main()
