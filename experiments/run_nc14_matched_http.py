"""Bounded counterbalanced HTTP control on reused validation; never a fresh NI test."""

import argparse
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import run_nc11_api as bench
from nc9_analysis import contrast

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k

ROOT = Path("artifacts/nc14_matched_http_v1")
PLAN = Path("configs/experiments/nc14_matched_http_v1.json")
EXPORT = Path("experiments/results/nc14_matched_http_v1.json")
PROTOCOL = Path("docs/nc14_quality_latency_protocol.md")


def workload_plan(ids, deep):
    if len(ids) != 100 or len(set(ids)) != 100 or len(deep) != 100:
        raise ValueError("exactly one hundred aligned queries/routes required")
    methods = ["adaptive", "global_fused", "shuffled"]
    blocks = []
    for block in range(3):
        routes, order = list(deep), list(ids)
        random.Random(1729 + block).shuffle(routes)
        random.Random(2729 + block).shuffle(order)
        blocks.append(
            {
                "query_ids": order,
                "method_order": methods[block:] + methods[:block],
                "shuffled_deep": dict(zip(map(str, ids), routes, strict=True)),
            }
        )
    return blocks


def prepare(repo):
    original = repo / "experiments/results/nc13_api_v1.json"
    verified = json.loads((repo / "experiments/results/nc13_api_verification_v1.json").read_text())
    if sha256_file(original) != verified["result_sha256"]:
        raise ValueError("original HTTP result not verified")
    result = json.loads(original.read_text())
    path = repo / "artifacts/nc13_api_v1/adaptive_c1.json"
    if sha256_file(path) != result["raw_trace_sha256"][path.name]:
        raise ValueError("original route trace drift")
    rows = json.loads(path.read_text())
    ids, deep = [r["query_id"] for r in rows], [r["routing"]["deep"] for r in rows]
    data = {
        "scope": "same previously observed100validation IDs; finite-workload shuffled control",
        "query_ids": ids,
        "adaptive_deep": dict(zip(map(str, ids), deep, strict=True)),
        "deep_calls_per_block": sum(deep),
        "blocks": workload_plan(ids, deep),
        "runner_sha256": sha256_file(Path(__file__)),
        "helper_sha256": sha256_file(Path(bench.__file__)),
        "pipeline_sha256": sha256_file(Path("configs/experiments/nc12_service_pipeline.json")),
        "protocol_sha256": sha256_file(PROTOCOL),
        "original_result_sha256": sha256_file(original),
        "original_routes_sha256": sha256_file(path),
    }
    with PLAN.open("x") as stream:
        stream.write(json.dumps(data, indent=2) + "\n")


def summary(rows, elapsed):
    seconds = np.asarray([r["seconds"] for r in rows])
    if not np.isfinite(seconds).all() or (seconds <= 0).any():
        raise ValueError("invalid measured durations")
    return {
        "requests": len(rows),
        "wall_seconds": elapsed,
        "p50_ms": float(np.quantile(seconds, 0.5) * 1000),
        "p95_ms": float(np.quantile(seconds, 0.95) * 1000),
        "requests_per_second": len(rows) / elapsed,
        "ce_pairs": sum(r["ce_pairs"] for r in rows),
        "ndcg_at_10": float(np.mean([r["metrics"]["ndcg_at_10"] for r in rows])),
    }


def measure(queries, method, routes, deadline):
    rows = []
    started = time.perf_counter()
    for row in queries:
        if time.monotonic() > deadline:
            raise TimeoutError("HTTP measurement cap")
        start = time.perf_counter()
        wire = (
            ("global_fused" if routes[str(row["query_id"])] else "fast")
            if method == "shuffled"
            else method
        )
        value = bench.request(
            "/api/search",
            {
                "domain": "company_policies",
                "query": row["query"],
                "query_id": row["query_id"],
                "methods": [wire],
                "k": 10,
            },
        )
        seconds = time.perf_counter() - start
        if [r["method"] for r in value["results"]] != [wire]:
            raise ValueError("actual server method mismatch")
        rows.append(
            {
                "query_id": row["query_id"],
                "wire_method": wire,
                "seconds": seconds,
                "ce_pairs": value["ce_pairs"],
                "routing": value.get("routing", {}).get(wire),
                "gold": value["gold"],
                "metrics": value["results"][0]["metrics"],
                "ranking": [r["doc_id"] for r in value["results"][0]["items"]],
            }
        )
    return rows, summary(rows, time.perf_counter() - started)


def analyze(data, plan):
    if data["plan_sha256"] != sha256_file(PLAN):
        raise ValueError("committed plan drift")
    pipeline = json.loads(Path("configs/experiments/nc12_service_pipeline.json").read_text())
    if (
        sha256_file(DEFAULT_ARCHIVE) != pipeline["archive_sha256"]
        or sha256_file(DEFAULT_SPLIT) != pipeline["split_sha256"]
    ):
        raise ValueError("original evaluation input drift")
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    ids = plan["query_ids"]
    if not set(ids) <= set(split.query_ids("validation")):
        raise ValueError("non-validation query")
    gold = {
        r.index: set(r.gold_docs_final_global)
        for r in load_archive_records(DEFAULT_ARCHIVE)
        if r.index in ids
    }
    canonical = {}
    first_quality = {}
    for b, block in enumerate(plan["blocks"]):
        for method in block["method_order"]:
            key = f"block{b}_{method}"
            path = ROOT / f"{key}.json"
            if sha256_file(path) != data["trace_sha256"][path.name]:
                raise ValueError("HTTP trace drift")
            rows = json.loads(path.read_text())
            if [r["query_id"] for r in rows] != block["query_ids"]:
                raise ValueError("query order drift")
            for row in rows:
                q = row["query_id"]
                if set(row["gold"]) != gold[q]:
                    raise ValueError("published gold mismatch")
                for metric, function in (("ndcg_at_10", ndcg_at_k), ("recall_at_10", recall_at_k)):
                    if not np.isclose(
                        function(row["ranking"], gold[q], 10),
                        row["metrics"][metric],
                        atol=1e-12,
                        rtol=0,
                    ):
                        raise ValueError("metric replay mismatch")
                deep = (
                    plan["adaptive_deep"][str(q)]
                    if method == "adaptive"
                    else block["shuffled_deep"][str(q)]
                    if method == "shuffled"
                    else True
                )
                if row["ce_pairs"] != 100 * deep:
                    raise ValueError("matched CE execution mismatch")
                expected_wire = (
                    ("global_fused" if deep else "fast") if method == "shuffled" else method
                )
                if row["wire_method"] != expected_wire:
                    raise ValueError("recorded wire method mismatch")
                if method == "adaptive" and row["routing"]["deep"] != deep:
                    raise ValueError("frozen adaptive route drift")
                if method != "shuffled":
                    identity = (row["ranking"], row["metrics"])
                    if (method, q) in canonical and canonical[method, q] != identity:
                        raise ValueError("repeated fixed-method quality drift")
                    canonical[method, q] = identity
                    if b == 0:
                        first_quality[method, q] = row["metrics"]["ndcg_at_10"]
            actual = data["workloads"][key]
            expected = summary(rows, actual["wall_seconds"])
            if any(not np.isclose(actual[k], v, atol=1e-9, rtol=0) for k, v in expected.items()):
                raise ValueError("HTTP summary replay mismatch")
        if (
            data["workloads"][f"block{b}_adaptive"]["ce_pairs"]
            != data["workloads"][f"block{b}_shuffled"]["ce_pairs"]
        ):
            raise ValueError("unmatched block budgets")
    group_of = {q: i for i, g in enumerate(split.groups["validation"]) for q in g}
    return {
        "requests_verified": 900,
        "unique_quality_queries": 100,
        "quality_groups": len({group_of[q] for q in ids}),
        "matched_actual_ce_per_block": True,
        "adaptive_minus_global_quality": contrast(
            np.array([first_quality["adaptive", q] for q in ids]),
            np.array([first_quality["global_fused", q] for q in ids]),
            [str(group_of[q]) for q in ids],
            1,
        ),
        "scope": "reused validation; three latency blocks are not300independent quality queries",
        "noninferiority_established": False,
    }


def main():
    def stop(signum, frame):
        raise InterruptedError(f"HTTP workload received signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    plan = json.loads(PLAN.read_text())
    for path, digest in (
        (Path(__file__), plan["runner_sha256"]),
        (Path(bench.__file__), plan["helper_sha256"]),
        (PROTOCOL, plan["protocol_sha256"]),
        (Path("configs/experiments/nc12_service_pipeline.json"), plan["pipeline_sha256"]),
    ):
        if sha256_file(path) != digest:
            raise ValueError("frozen HTTP plan drift")
    if (
        json.loads(Path("artifacts/nc13_safe_completion_v1/status.json").read_text())["state"]
        != "finished"
    ):
        raise ValueError("NC13 queue must finish before this GPU workload")
    if subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    ).strip():
        raise ValueError("another GPU worker is active")
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        raise ValueError("commit before measured execution")
    ROOT.mkdir(exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8767))
    env = os.environ.copy()
    env.update(
        TP_DEVICE="cuda",
        TP_DOMAINS="company_policies",
        TP_PIPELINE_MANIFEST="configs/experiments/nc12_service_pipeline.json",
        TP_CACHE_DIR="artifacts/nc12_service_cache",
        TP_DB_URL="none",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    started = time.monotonic()
    with (ROOT / "server.log").open("x") as log:
        server = subprocess.Popen(
            [sys.executable, "-u", __file__, "--serve"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            while time.monotonic() - started < 600:
                if server.poll() is not None:
                    raise RuntimeError("server exited")
                try:
                    health = bench.request("/api/health")
                    if health["status"] == "failed":
                        raise RuntimeError("server loading failed")
                    if health["status"] == "ready":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("startup cap")
            startup = time.monotonic() - started
            queries = bench.request("/api/domains/company_policies/examples?limit=100&seed=1729")
            if [q["query_id"] for q in queries] != plan["query_ids"]:
                raise ValueError("fixed sample mismatch")
            by_id = {q["query_id"]: q for q in queries}
            workloads = {}
            deadline = time.monotonic() + 600
            for b, block in enumerate(plan["blocks"]):
                selected = [by_id[q] for q in block["query_ids"]]
                for method in block["method_order"]:
                    wire = "adaptive" if method == "adaptive" else "global_fused"
                    for q in selected[:3]:
                        if time.monotonic() > deadline:
                            raise TimeoutError("HTTP warmup cap")
                        bench.request(
                            "/api/search",
                            {
                                "domain": "company_policies",
                                "query": q["query"],
                                "methods": [wire],
                                "k": 10,
                            },
                        )
                    rows, measured = measure(selected, method, block["shuffled_deep"], deadline)
                    key = f"block{b}_{method}"
                    (ROOT / f"{key}.json").write_text(json.dumps(rows))
                    workloads[key] = measured
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    data = {
        "source": source,
        "plan_sha256": sha256_file(PLAN),
        "startup_seconds": startup,
        "workloads": workloads,
        "profiles_at_ready": json.loads((ROOT / "profiles.json").read_text()),
        "cold_cache_measured": False,
        "request_peak_vram_measured": False,
        "trace_sha256": {p.name: sha256_file(p) for p in ROOT.glob("block*.json")},
    }
    data["analysis"] = analyze(data, plan)
    with EXPORT.open("x") as stream:
        stream.write(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--evidence-repo", type=Path, default=Path.cwd())
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    bench.ROOT = ROOT
    if args.prepare:
        prepare(args.evidence_repo)
    elif args.serve:
        bench.serve()
    elif args.verify:
        saved = json.loads(EXPORT.read_text())
        if saved["analysis"] != analyze(saved, json.loads(PLAN.read_text())):
            raise ValueError("analysis replay mismatch")
        print(saved["analysis"])
    else:
        main()
