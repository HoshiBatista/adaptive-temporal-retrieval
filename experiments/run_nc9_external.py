"""Frozen external retrieval queue; waits for NC9, then uses one CUDA model at a time."""

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import run_nc8_ce_size as old
import run_nc9_matched_steps as nc9
from nc9_analysis import contrast
from nc9_external_support import (
    build_sparse,
    dump_row,
    fit_transfer_router,
    metric_parity,
    route,
    sparse_search,
)

from temporalproof.data.source import sha256_file
from temporalproof.data.tempo import TempoDocument, TempoExample
from temporalproof.data.timelyqa import Document
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.selective_latency import selective_fusion
from temporalproof.retrieval.dense import DenseIndex
from temporalproof.retrieval.encoder import DEFAULT_MODEL, verify_model
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.reranker import MINILM
from temporalproof.retrieval.reranker import verify_model as verify_ce
from temporalproof.routing.adaptive import feature_row, version_features
from temporalproof.routing.features import extract_features
from temporalproof.training.listwise import rerank

ROOT = Path("artifacts/nc9_external_v1")
PLAN = Path("configs/experiments/nc9_external_v1.json")
PROTOCOL = Path("docs/nc9_external_protocol.md")
MANIFEST = Path("configs/datasets/nc9_tempo_sources_v1.json")
GROUPS = Path("artifacts/research_nc9_20261210/tempo_group_plan.json")
AUDIT = Path("experiments/results/nc9_tempo_audit_v1.json")
EXPORT = Path("experiments/results/nc9_external_v1.json")


def prepare():
    reference = old.reference()
    verify_model(DEFAULT_MODEL)
    verify_ce(MINILM.directory, MINILM)
    tuned = old.REFERENCE / "r2b_checkpoint/model.safetensors"
    if sha256_file(tuned) != reference["r2b_checkpoint_sha256"]:
        raise ValueError("tuned E5 checkpoint mismatch")
    audit = json.loads(AUDIT.read_text())
    if sha256_file(GROUPS) != audit["raw_group_plan_sha256"]:
        raise ValueError("audited group plan drift")
    manifest = json.loads(MANIFEST.read_text())
    root = Path("data/raw/tempo") / manifest["revision"]
    for item in manifest["files"]:
        if (root / item["path"]).stat().st_size != item["size"] or sha256_file(
            root / item["path"]
        ) != item["sha256"]:
            raise ValueError("external data drift")
    return {
        "manifest_sha256": sha256_file(MANIFEST),
        "audit_sha256": sha256_file(AUDIT),
        "group_plan_sha256": sha256_file(GROUPS),
        "domains": manifest["domains"],
        "queries": audit["eligible_queries"],
        "groups": audit["eligible_groups"],
        "e5_zero_sha256": sha256_file(DEFAULT_MODEL / "model.safetensors"),
        "e5_tuned_sha256": reference["r2b_checkpoint_sha256"],
        "ce_zero_sha256": sha256_file(MINILM.directory / "model.safetensors"),
        "ce_tuned_sha256": reference["r3_checkpoint_sha256"],
        "pool": 300,
        "head": 100,
        "query_tokens": 128,
        "passage_tokens": 512,
        "ce_tokens": 384,
        "batch_size": 64,
        "fusion_alpha": 0.25,
        "rrf_offset": 60,
        "runtime_limit_seconds": 10800,
        "wait_limit_seconds": 7200,
        "protocol_sha256": sha256_file(PROTOCOL),
        "metric_parity": metric_parity(),
    }


def freeze_router(source):
    result = json.loads(nc9.EXPORT.read_text())
    plan = json.loads(nc9.PLAN.read_text())
    ids = plan["score_ids"]
    previous = {r["query_id"]: r for r in old.nf.read_rows(old.REFERENCE / "outcomes.jsonl")}
    predictions = {r["query_id"]: r for r in old.nf.read_rows(old.REFERENCE / "predictions.jsonl")}
    gains = []
    for seed in (1729, 1730, 1731):
        name = f"n1241_seed{seed}"
        rows, _ = nc9.verify_checkpoint(name, 388, source)
        if (
            sha256_file(nc9.ROOT / name / "step388/summary.json")
            != result["checkpoints"][f"{name}_step388"]["summary_sha256"]
            or [r["query_id"] for r in rows] != ids
        ):
            raise ValueError("Company-only teacher input mismatch")
        gains.append(
            [
                r["ndcg_at_10"] - previous[r["query_id"]]["quality"]["fast"]["ndcg_at_10"]
                for r in rows
            ]
        )
    params = fit_transfer_router([predictions[q]["features"] for q in ids], np.array(gains).T)
    write_new(ROOT / "router.json", params)
    write_new(
        ROOT / "final_model_manifest.json",
        {
            "router_sha256": sha256_file(ROOT / "router.json"),
            "teacher_export_sha256": sha256_file(nc9.EXPORT),
            "company_queries": len(ids),
            "algorithm": "predeclared mean-target full Ridge refit; no external rows in training",
            "source_commit": source["git_commit"],
            "frozen_utc": datetime.now(UTC).isoformat(),
        },
    )


def domain_job(domain):
    import pyarrow.parquet as pq
    import torch

    from temporalproof.retrieval.portable_encoder import PortableEncoder
    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    plan = json.loads(PLAN.read_text())
    if prepare() != plan:
        raise ValueError("external frozen plan drift")
    models = json.loads((ROOT / "final_model_manifest.json").read_text())
    if sha256_file(ROOT / "router.json") != models["router_sha256"]:
        raise ValueError("frozen router drift")
    params = json.loads((ROOT / "router.json").read_text())
    manifest = json.loads(MANIFEST.read_text())
    raw = Path("data/raw/tempo") / manifest["revision"]
    out = ROOT / domain
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    docs = sorted(
        [
            TempoDocument.model_validate(r)
            for r in pq.read_table(raw / f"documents/{domain}.parquet").to_pylist()
        ],
        key=lambda d: d.id,
    )
    eligible = {
        r["query_id"]
        for r in json.loads(GROUPS.read_text())["queries"]
        if r["domain"] == domain and r["eligible"]
    }
    examples = sorted(
        [
            TempoExample.model_validate(r)
            for r in pq.read_table(raw / f"examples/{domain}.parquet").to_pylist()
            if r["id"] in eligible
        ],
        key=lambda e: e.id,
    )
    if not examples:
        raise ValueError("no eligible queries")
    strings = [d.content for d in docs]
    id_map = {d.id: i for i, d in enumerate(docs)}
    write_new(out / "document_ids.json", [d.id for d in docs])
    db = build_sparse(out / "bm25.sqlite", strings)
    sparse = {e.id: sparse_search(db, e.query, len(docs), 300) for e in examples}
    db.close()
    old.nf.write_rows(
        out / "sparse.jsonl",
        [{"query_id": q, "hits": [[h.doc_id, h.score] for h in hs]} for q, hs in sparse.items()],
    )
    durations = {"load_and_sparse_seconds": time.monotonic() - started}
    rankings = {e.id: {"bm25": [h.doc_id for h in sparse[e.id]]} for e in examples}
    dense_ft, fast = {}, {}
    profiles = {}
    for tag, weights in (("zero", DEFAULT_MODEL), ("tuned", old.REFERENCE / "r2b_checkpoint")):
        tick = time.monotonic()
        encoder = PortableEncoder(weights=weights, device="cuda", seed=1729)
        expected = plan[f"e5_{tag}_sha256"]
        if encoder.weights_sha256 != expected:
            raise ValueError("encoder checkpoint drift")
        vectors = encoder.encode(strings, kind="passage", max_length=512, batch_size=64)
        np.save(out / f"{tag}_vectors.npy", vectors)
        query_vectors = encoder.encode(
            [e.query for e in examples], kind="query", max_length=128, batch_size=64
        )
        index = DenseIndex(np.arange(len(docs)), vectors)
        for i, e in enumerate(examples):
            dense = index.search(query_vectors[i], 300)
            hybrid = reciprocal_rank_fusion([sparse[e.id], dense], 300, 60)
            rankings[e.id][f"{tag}_dense"] = [h.doc_id for h in dense]
            rankings[e.id][f"{tag}_hybrid"] = [h.doc_id for h in hybrid]
            if tag == "tuned":
                dense_ft[e.id], fast[e.id] = dense, hybrid
        profiles[f"e5_{tag}"] = old.nf.device_profile(torch, "cuda")
        durations[f"e5_{tag}_seconds"] = time.monotonic() - tick
        del encoder, index, vectors, query_vectors
        gc.collect()
        torch.cuda.empty_cache()
        print(domain, tag, "dense/hybrid ranks complete", flush=True)
    features = []
    for e in examples:
        hits = fast[e.id]
        documents = {
            h.doc_id: Document(global_doc_id=h.doc_id, text=strings[h.doc_id]) for h in hits
        }
        features.append(
            feature_row(
                extract_features(e.query, None, sparse[e.id], dense_ft[e.id], hits, documents),
                version_features(e.query, [strings[h.doc_id] for h in hits[:10]]),
            )
        )
    deep, margin = route(params, features)
    old.nf.write_rows(
        out / "predeep_decisions.jsonl",
        [
            {"query_id": e.id, "features": f, "deep": a, "margin_deep": b}
            for e, f, a, b in zip(examples, features, deep, margin, strict=True)
        ],
    )
    for tag, weights in (("zero", None), ("tuned", old.REFERENCE / "r3_checkpoint")):
        tick = time.monotonic()
        model = PortableCrossEncoder(weights=weights, device="cuda", seed=1729)
        if model.weights_sha256 != plan[f"ce_{tag}_sha256"]:
            raise ValueError("CE checkpoint drift")
        with (out / f"ce_{tag}_traces.jsonl").open("x") as stream:
            for i, e in enumerate(examples):
                order = rankings[e.id]["tuned_hybrid"]
                logits, _ = model.score(
                    e.query, [strings[d] for d in order[:100]], max_length=384, batch_size=64
                )
                values = dict(zip(order[:100], logits.tolist(), strict=True))
                fused = selective_fusion(order, values, 100)
                rankings[e.id][f"{tag}_fusion"] = fused
                if tag == "tuned":
                    rankings[e.id]["ce_direct"] = rerank(order, logits.tolist(), 100)
                    for k in (25, 50):
                        rankings[e.id][f"fixed{k}"] = selective_fusion(
                            order, {d: values[d] for d in order[:k]}, k
                        )
                    rankings[e.id]["router"] = fused if deep[i] else order
                    rankings[e.id]["margin_rule"] = fused if margin[i] else order
                dump_row(stream, {"query_id": e.id, "logits": logits.tolist(), "ranking": fused})
        profiles[f"ce_{tag}"] = old.nf.device_profile(torch, "cuda")
        durations[f"ce_{tag}_seconds"] = time.monotonic() - tick
        del model
        gc.collect()
        torch.cuda.empty_cache()
    # Freeze all ranks before consulting gold for metrics.
    old.nf.write_rows(
        out / "rankings.jsonl", [{"query_id": e.id, "rankings": rankings[e.id]} for e in examples]
    )
    results = []
    for e in examples:
        gold = {id_map[d] for d in e.gold_ids}
        quality = {
            name: {
                "ndcg_at_10": ndcg_at_k(rank, gold, 10),
                "recall_at_10": recall_at_k(rank, gold, 10),
                "recall_at_100": recall_at_k(rank, gold, 100),
            }
            for name, rank in rankings[e.id].items()
        }
        results.append({"query_id": e.id, "quality": quality})
    old.nf.write_rows(out / "outcomes.jsonl", results)
    durations["total_seconds"] = time.monotonic() - started
    write_new(
        out / "summary.json",
        {
            "domain": domain,
            "documents": len(docs),
            "queries": len(examples),
            "durations": durations,
            "profiles": profiles,
            "sqlite_version": __import__("sqlite3").sqlite_version,
            "hashes": {p.name: sha256_file(p) for p in out.iterdir() if p.is_file()},
            "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
            "router_fraction": float(np.mean(deep)),
            "margin_fraction": float(np.mean(margin)),
        },
    )


def aggregate(plan, source):
    group = {
        (r["domain"], r["query_id"]): r["group"]
        for r in json.loads(GROUPS.read_text())["queries"]
        if r["eligible"]
    }
    outcomes, labels, rates = [], [], []
    summaries = {}
    domain_means = {}
    for domain in plan["domains"]:
        path = ROOT / domain
        s = json.loads((path / "summary.json").read_text())
        for name, h in s["hashes"].items():
            if sha256_file(path / name) != h:
                raise ValueError("external completed artifact drift")
        if s["source_snapshot_sha256"] != source["source_snapshot_sha256"]:
            raise ValueError("external source drift")
        summaries[domain] = sha256_file(path / "summary.json")
        rows = old.nf.read_rows(path / "outcomes.jsonl")
        decisions = old.nf.read_rows(path / "predeep_decisions.jsonl")
        if [r["query_id"] for r in rows] != [r["query_id"] for r in decisions]:
            raise ValueError("decision/outcome coverage mismatch")
        outcomes.extend(rows)
        labels.extend(group[domain, r["query_id"]] for r in rows)
        rates.extend(bool(r["deep"]) for r in decisions)
        domain_means[domain] = {
            m: float(np.mean([r["quality"][m]["ndcg_at_10"] for r in rows]))
            for m in rows[0]["quality"]
        }
    if len(outcomes) != plan["queries"] or len(set(labels)) != plan["groups"]:
        raise ValueError("external final coverage mismatch")
    quality = {
        m: np.array([r["quality"][m]["ndcg_at_10"] for r in outcomes])
        for m in outcomes[0]["quality"]
    }
    rate = float(np.mean(rates))
    expected = quality["tuned_hybrid"] + rate * (quality["tuned_fusion"] - quality["tuned_hybrid"])
    pairs = {
        "P1_tuning": contrast(quality["tuned_hybrid"], quality["zero_hybrid"], labels, 3),
        "P2_global": contrast(quality["tuned_fusion"], quality["tuned_hybrid"], labels, 3),
        "P3_router": contrast(quality["router"], expected, labels, 3),
    }
    write_new(
        EXPORT,
        {
            "stage": "NC9_EXTERNAL_CONFIRMATION",
            "source_commit": source["git_commit"],
            "source_snapshot_sha256": source["source_snapshot_sha256"],
            "plan_sha256": sha256_file(PLAN),
            "protocol_sha256": sha256_file(PROTOCOL),
            "model_manifest_sha256": sha256_file(ROOT / "final_model_manifest.json"),
            "queries": len(outcomes),
            "groups": len(set(labels)),
            "primary_family": pairs,
            "means": {
                m: {
                    metric: float(np.mean([r["quality"][m][metric] for r in outcomes]))
                    for metric in ("ndcg_at_10", "recall_at_10", "recall_at_100")
                }
                for m in quality
            },
            "per_domain_descriptive_ndcg": domain_means,
            "macro_domain_descriptive_ndcg": {
                m: float(np.mean([d[m] for d in domain_means.values()])) for m in quality
            },
            "router_fraction": rate,
            "mean_ce_pairs_proxy": 100 * rate,
            "random_same_fraction_expected_ndcg": float(expected.mean()),
            "summary_sha256": summaries,
            "official_full_protocol_reproduction": False,
            "native_valid_time_capability_established": False,
            "cost_scope": "cached routing/prefix proxies; end-to-end live latency unmeasured",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--domain", choices=("history", "hsm", "politics"))
    args = parser.parse_args()
    if args.domain:
        domain_job(args.domain)
        return
    plan = prepare()
    if args.prepare:
        write_new(PLAN, plan)
        return
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        parser.error("commit external protocol/code/plan before launch")
    if json.loads(PLAN.read_text()) != plan:
        raise ValueError("external plan drift")
    files = [
        Path(__file__),
        Path("experiments/nc9_external_support.py"),
        PROTOCOL,
        PLAN,
        MANIFEST,
        AUDIT,
        GROUPS,
        Path(nc9.__file__),
        nc9.PROTOCOL,
        nc9.PLAN,
        Path("experiments/nc9_analysis.py"),
        Path(old.__file__),
        Path("experiments/nc8_saved_diagnostics.py"),
        old.PLAN,
        old.CONFIG,
    ]
    pinned = {str(p): sha256_file(p) for p in files}
    ROOT.mkdir(parents=True, exist_ok=False)
    write_new(ROOT / "frozen_inputs.json", {"source": source, "hashes": pinned})
    started = time.monotonic()
    state = {"state": "waiting_for_nc9", "jobs": [], "started_utc": datetime.now(UTC).isoformat()}

    def save():
        state.update(
            updated_utc=datetime.now(UTC).isoformat(), elapsed_seconds=time.monotonic() - started
        )
        temp = ROOT / "status.tmp"
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(ROOT / "status.json")

    def unchanged():
        if (
            any(sha256_file(Path(p)) != h for p, h in pinned.items())
            or source_snapshot(Path.cwd())["source_snapshot_sha256"]
            != source["source_snapshot_sha256"]
        ):
            raise ValueError("external frozen input drift")

    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    save()
    try:
        while True:
            unchanged()
            status = json.loads((nc9.ROOT / "status.json").read_text())
            if status["state"] == "finished":
                break
            if status["state"] in ("failed", "budget_exhausted", "stopped_by_user"):
                raise RuntimeError("upstream NC9 did not finish successfully")
            if time.monotonic() - started > plan["wait_limit_seconds"]:
                raise TimeoutError("NC9 dependency wait exhausted")
            save()
            time.sleep(15)
        freeze_router(source)
        evaluation_start = time.monotonic()
        for domain in plan["domains"]:
            unchanged()
            entry = {"domain": domain, "state": "running"}
            state["jobs"].append(entry)
            state.update(state="running", current_domain=domain)
            save()
            remaining = plan["runtime_limit_seconds"] - (time.monotonic() - evaluation_start)
            if remaining <= 0:
                raise TimeoutError("external execution budget exhausted")
            with (ROOT / f"{domain}.log").open("x") as log:
                result = subprocess.run(
                    [sys.executable, "-u", str(Path(__file__)), "--domain", domain],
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
                raise RuntimeError("external domain failed; partials retained")
        unchanged()
        aggregate(plan, source)
        state["state"] = "finished"
        save()
    except BaseException as e:
        state.update(state="failed", error=str(e))
        save()
        raise


if __name__ == "__main__":
    main()
