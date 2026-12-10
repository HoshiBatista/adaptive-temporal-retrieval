"""Continue NC7, reusing verified full E5 and restarting the incomplete CE from base."""

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from temporalproof.evaluation import nested_fold as nf
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.nested_budget import evaluate, fit_models, pooled_summary
from temporalproof.evaluation.nested_router import load_fold
from temporalproof.training.nested_plan import NestedConfig, load_plan

ORIGINAL = Path("artifacts/nc7_nested_replication_v1")
ROOT = Path("artifacts/nc7_resume_20261210_v1")
ADDENDUM = Path("docs/nc7_resume_protocol_20261210.md")
INVENTORY = Path("experiments/results/nc7_interrupted_manifest_v1.json")
CONFIG = ROOT / "outer2_config.json"
LIMIT = 75 * 60


def recovered_e5_epochs(log):
    records = []
    for line in log.read_text().splitlines():
        if "R3 training from pinned base" in line:
            break
        if ': {"epoch":' in line:
            records.append(json.loads(line[line.index("{") :]))
    if [r["epoch"] for r in records] != [1, 2, 3] or any(
        r["steps"] <= 0 or r["examples"] <= 0 or r["dropped_short_pool"] != 0 for r in records
    ):
        raise ValueError("original log does not prove full3epoch E5 training")
    return records


def validate_root_only(original, resumed):
    a, b = original.model_dump(), resumed.model_dump()
    differences = {k for k in a if a[k] != b[k]}
    if differences != {"root"}:
        raise ValueError("continuation changes more than artifact root")


def verify_originals():
    inventory = json.loads(INVENTORY.read_text())
    if source_snapshot(Path.cwd())["source_snapshot_sha256"] != inventory["source_snapshot_sha256"]:
        raise ValueError("original research source changed; cannot transparently resume")
    for entry in inventory["completed_pairs"]:
        i, name = entry["outer_fold"], entry["job"]
        config = NestedConfig.model_validate_json(
            Path(f"configs/experiments/nc7_nested_replication_v1/outer{i}.json").read_text()
        )
        _, summary = load_fold(config, load_plan(config), name)
        folder = Path(config.root) / name
        for file, key in (
            ("summary.json", "summary_sha256"),
            ("predictions.jsonl", "predictions_sha256"),
            ("outcomes.jsonl", "outcomes_sha256"),
        ):
            if nf.sha256_file(folder / file) != entry[key]:
                raise ValueError("completed original artifact changed")
        if (
            summary["r2b_checkpoint_sha256"] != entry["r2b_checkpoint_sha256"]
            or summary["r3_checkpoint_sha256"] != entry["r3_checkpoint_sha256"]
        ):
            raise ValueError("completed checkpoint differs from committed inventory")
    for weight in inventory["interrupted_pair"]["saved_weights"]:
        if nf.sha256_file(ORIGINAL / weight["path"]) != weight["sha256"]:
            raise ValueError("interrupted final E5 checkpoint changed")
    public = json.loads(Path("experiments/results/nc7_outer1_descriptive_v1.json").read_text())
    first = ORIGINAL / "outer1/evaluation"
    if (
        nf.sha256_file(first / "summary.json") != public["evaluation_sha256"]
        or nf.sha256_file(first / "per_query.json") != public["per_query_sha256"]
    ):
        raise ValueError("completed first-block evaluation changed")
    return inventory


def finish_inner2(config):
    import torch

    from temporalproof.retrieval.portable_encoder import DEFAULT_MODEL, PortableE5
    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    inventory = verify_originals()
    plan = load_plan(config)
    fold = next(f for f in plan["folds"] if f["name"] == "inner2")
    original_config = NestedConfig.model_validate_json(
        Path("configs/experiments/nc7_nested_replication_v1/outer2.json").read_text()
    )
    validate_root_only(original_config, config)
    previous = ORIGINAL / "outer2/inner2"
    manifest = json.loads((previous / "manifest.json").read_text())
    if (
        manifest["plan_sha256"] != config.plan_sha256
        or json.loads((previous / "fold.json").read_text()) != fold
    ):
        raise ValueError("interrupted fold/config binding changed")
    epochs = recovered_e5_epochs(ORIGINAL / "outer2_inner2.log")
    records = nf.load_archive_records(nf.DEFAULT_ARCHIVE)
    split = nf.SplitManifest.model_validate_json(nf.DEFAULT_SPLIT.read_text())
    nf.verify_split(split, records, nf.ARCHIVE_SHA256)
    by_id = {r.index: r for r in records}
    documents = sorted((d for r in records for d in r.docs_ko), key=lambda d: d.global_doc_id)
    doc_ids = np.array([d.global_doc_id for d in documents], dtype=np.int64)
    texts = {d.global_doc_id: d.text for d in documents}
    text_key = {d: nf.normalize(t) for d, t in texts.items()}
    r2 = nf.FinetuneConfig.model_validate_json(Path(config.r2b_config).read_text())
    r3 = nf.RerankConfig.model_validate_json(Path(config.r3_config).read_text())
    if r2.device != "cuda" or r3.device != "cuda" or r3.max_epochs != 2:
        raise ValueError("original CUDA schedule required")
    fit_ids, ids = fold["fit_ids"], fold["score_ids"]
    count = sum(len(by_id[q].gold_docs_final_global) for q in fit_ids)
    if any(
        e["examples"] != count or e["steps"] != math.ceil(count / r2.batch_size) for e in epochs
    ):
        raise ValueError("recovered E5 epoch support differs from frozen fit")
    prepared = Path(config.root) / "prepare"
    cache = json.loads((prepared / "summary.json").read_text())
    if (
        cache["plan_sha256"] != config.plan_sha256
        or nf.sha256_file(prepared / "lexical.jsonl") != cache["lexical_sha256"]
    ):
        raise ValueError("training lexical cache changed")
    lexical = {
        r["query_id"]: [nf.Hit(d, s) for d, s in r["hits"]]
        for r in nf.read_rows(prepared / "lexical.jsonl")
    }
    out = Path(config.root) / "inner2"
    out.mkdir(parents=True, exist_ok=False)
    source = source_snapshot(Path.cwd())
    base = {
        "config": config.model_dump(),
        "config_sha256": nf.sha256_file(CONFIG),
        "source_snapshot_sha256": source["source_snapshot_sha256"],
        "archive_sha256": nf.ARCHIVE_SHA256,
        "plan_sha256": config.plan_sha256,
        "new_validation_transfer_test_inference": False,
        "tokenizer": nf.TOKENIZER_VERSION,
        "continuation": {
            "reused_e5": True,
            "ce_restarted_from_pinned_base": True,
            "original_attempt_manifest_sha256": nf.sha256_file(previous / "manifest.json"),
            "original_log_sha256": nf.sha256_file(ORIGINAL / "outer2_inner2.log"),
            "driver_sha256": nf.sha256_file(Path(__file__)),
        },
    }
    write_new(out / "manifest.json", base)
    write_new(out / "fold.json", fold)
    shutil.copytree(previous / "r2b_checkpoint", out / "r2b_checkpoint")
    expected = inventory["interrupted_pair"]["saved_weights"][0]["sha256"]
    if nf.sha256_file(out / "r2b_checkpoint/model.safetensors") != expected:
        raise ValueError("copied E5 differs")
    encoder = PortableE5(out / "r2b_checkpoint", device="cuda", seed=config.seed)
    corpus = encoder.encode(
        [d.text for d in documents],
        kind="passage",
        max_length=r2.passage_inference_max_length,
        batch_size=r2.inference_batch_size,
    )
    vectors = encoder.encode(
        [by_id[q].query_ko for q in ids],
        kind="query",
        max_length=r2.query_max_length,
        batch_size=r2.inference_batch_size,
    )
    dense = dict(
        zip(ids, nf.dense_rankings(vectors, corpus, doc_ids, r2.candidate_depth), strict=True)
    )
    del encoder, corpus, vectors
    gc.collect()
    torch.cuda.empty_cache()
    fused = {
        q: nf.reciprocal_rank_fusion([lexical[q], dense[q]], r2.candidate_depth, r2.rrf_offset)
        for q in ids
    }
    fast = {q: [h.doc_id for h in fused[q]] for q in ids}
    doc_map = {d.global_doc_id: d for d in documents}
    features = {
        q: nf.feature_row(
            nf.extract_features(
                by_id[q].query_ko,
                by_id[q].query_insert_time,
                lexical[q][:100],
                dense[q][:100],
                fused[q][:100],
                doc_map,
            ),
            nf.version_features(by_id[q].query_ko, [texts[d] for d in fast[q][:10]]),
        )
        for q in ids
    }

    def note(message):
        print(f"[{time.strftime('%H:%M:%S')}] resumed_inner2: {message}", flush=True)

    model = PortableCrossEncoder(device="cuda", seed=config.seed)
    ce_base = model.weights_sha256
    note("Reused verified E5; restarting CE from pinned base for full2epochs")
    ce_epochs = nf.fit_model(
        model, by_id, fit_ids, lexical, texts, text_key, r3, cross_encoder=True, note=note
    )
    ce_sha = model.save(out / "r3_checkpoint")
    outcomes = nf.score_fold(model, ids, by_id, texts, fast, features, config, r3, out)
    summary = {
        **base,
        "stage": "NESTED_FOLD",
        "fold": fold,
        "fit_ids_sha256": nf.ids_digest(fit_ids),
        "score_ids_sha256": nf.ids_digest(ids),
        "e5_base_sha256": nf.sha256_file(DEFAULT_MODEL / "model.safetensors"),
        "ce_base_sha256": ce_base,
        "r2b_checkpoint_sha256": expected,
        "r3_checkpoint_sha256": ce_sha,
        "r2b_epochs": epochs,
        "r3_epochs": ce_epochs,
        "epoch_policy": "fixed final3/2; no score-fold selection",
        "lexical_sha256": cache["lexical_sha256"],
        "router_sha256": None,
        "outcomes_sha256": nf.sha256_file(out / "outcomes.jsonl"),
        "predictions_sha256": nf.sha256_file(out / "predictions.jsonl"),
        "device_profile": nf.device_profile(torch, "cuda"),
        **outcomes,
    }
    write_new(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inner2", action="store_true", help="internal child job")
    args = parser.parse_args()
    if args.inner2:
        finish_inner2(NestedConfig.model_validate_json(CONFIG.read_text()))
        return
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        parser.error("commit continuation driver/addendum before execution")
    inventory = verify_originals()
    epochs = recovered_e5_epochs(ORIGINAL / "outer2_inner2.log")
    original = NestedConfig.model_validate_json(
        Path("configs/experiments/nc7_nested_replication_v1/outer2.json").read_text()
    )
    config = original.model_copy(update={"root": str(ROOT / "outer2")})
    validate_root_only(original, config)
    ROOT.mkdir(parents=True, exist_ok=False)
    write_new(CONFIG, config.model_dump())
    (ROOT / "outer2").mkdir()
    for name in ("prepare", "inner0", "inner1"):
        (ROOT / "outer2" / name).symlink_to(
            (ORIGINAL / "outer2" / name).resolve(), target_is_directory=True
        )
    pinned = [
        Path(__file__),
        ADDENDUM,
        INVENTORY,
        CONFIG,
        Path(config.plan),
        Path(config.r2b_config),
        Path(config.r3_config),
        Path("docs/nc7_nested_replication_protocol.md"),
    ]
    hashes = {str(p): nf.sha256_file(p) for p in pinned}
    write_new(
        ROOT / "resume_manifest.json",
        {
            "source_commit": source["git_commit"],
            "original_source_commit": inventory["source_commit"],
            "source_snapshot_sha256": source["source_snapshot_sha256"],
            "reused_completed_pairs": inventory["completed_pairs"],
            "recovered_e5_epochs": epochs,
            "pinned_sha256": hashes,
            "user_resume_date": "2026-12-10",
            "session_limit_seconds": LIMIT,
        },
    )
    started = time.monotonic()
    state = {"state": "resuming", "reused_complete_pairs": 7, "jobs": []}

    def save():
        state["updated_utc"] = datetime.now(UTC).isoformat()
        state["elapsed_seconds"] = time.monotonic() - started
        temp = ROOT / "status.tmp"
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(ROOT / "status.json")

    def unchanged():
        if source_snapshot(Path.cwd())["source_snapshot_sha256"] != source[
            "source_snapshot_sha256"
        ] or any(nf.sha256_file(Path(p)) != h for p, h in hashes.items()):
            raise ValueError("continuation source/driver/config drift")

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
        for name in ("inner2", "inner3", "outer"):
            unchanged()
            if name == "outer":
                fitted = fit_models(config)
                model_path = Path(config.root) / "budget_fit/models.json"
                hashes[str(model_path)] = fitted["models_sha256"]
                write_new(Path(config.root) / "budget_fit/summary.json", fitted)
            command = (
                [sys.executable, "-u", str(Path(__file__)), "--inner2"]
                if name == "inner2"
                else [
                    sys.executable,
                    "-u",
                    "-m",
                    "temporalproof.evaluation.nested_fold",
                    "--config",
                    str(CONFIG),
                    "--job",
                    name,
                    "--output-dir",
                    str(Path(config.root) / name),
                ]
            )
            if name == "outer":
                command.extend(
                    ["--budget-model", str(Path(config.root) / "budget_fit/models.json")]
                )
            job = {"job": name, "state": "running", "started_utc": datetime.now(UTC).isoformat()}
            state["jobs"].append(job)
            state.update(state="running", current_job=name)
            save()
            remaining = LIMIT - (time.monotonic() - started)
            if remaining <= 0:
                raise subprocess.TimeoutExpired("resume budget", LIMIT)
            with (ROOT / f"{name}.log").open("x") as log:
                completed = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=remaining
                )
            job.update(
                state="finished" if not completed.returncode else "failed",
                returncode=completed.returncode,
            )
            save()
            if completed.returncode:
                raise RuntimeError(f"resumed {name} failed")
            unchanged()
            load_fold(config, load_plan(config), name)
        evaluate(config)
        verify_originals()
        first = NestedConfig.model_validate_json(
            Path("configs/experiments/nc7_nested_replication_v1/outer1.json").read_text()
        )
        result = pooled_summary([first, config])
        result.update(
            source_commit=inventory["source_commit"],
            source_snapshot_sha256=source["source_snapshot_sha256"],
            protocol_sha256=nf.sha256_file(Path("docs/nc7_nested_replication_protocol.md")),
            continuation={
                "source_commit": source["git_commit"],
                "resume_manifest_sha256": nf.sha256_file(ROOT / "resume_manifest.json"),
                "addendum_sha256": nf.sha256_file(ADDENDUM),
                "driver_sha256": nf.sha256_file(Path(__file__)),
                "reused_complete_pairs": 7,
                "remaining_pairs_completed": 3,
                "reused_interrupted_final_e5": True,
                "interrupted_ce_restarted_from_base": True,
            },
            completed_utc=datetime.now(UTC).isoformat(),
            full_planned_study_complete=True,
        )
        unchanged()
        write_new(Path("experiments/results/nc7_nested_replication_v1.json"), result)
        lines = [
            "# NC7 — completed after explicit user-authorized continuation",
            "",
            (
                "Original stopped attempt and seven completed pairs preserved. "
                "Remaining three pairs completed; interrupted CE restarted from pinned base, "
                "verified final E5 reused."
            ),
            "",
            "Development procedural holdouts; conditional CIs; no live selective-K latency.",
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
                "Actual pair budgets may differ. Inspect both folds and controls before claims.",
                "",
                (
                    "Protocols: docs/nc7_nested_replication_protocol.md and "
                    "docs/nc7_resume_protocol_20261210.md."
                ),
            ]
        )
        with Path("docs/nc7_nested_replication_results.md").open("x") as f:
            f.write("\n".join(lines) + "\n")
        state["state"] = "finished"
        save()
    except BaseException as e:
        state.update(
            state="budget_exhausted" if isinstance(e, subprocess.TimeoutExpired) else "failed",
            error=str(e),
            complete_pooled_result=False,
        )
        save()
        raise


if __name__ == "__main__":
    main()
