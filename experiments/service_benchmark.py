"""SVC: parity and latency of the demo service over real HTTP.

Starts `temporalproof-serve` as a subprocess on the local Mac checkpoints, then:

1. parity: all 495 Company validation queries, methods fast + var_ce, concurrency 1. The
   served fast top-50 is compared with the R2b candidate file and per-query nDCG@10 with
   the committed VAR-CE validation run (`artifacts/var_ce/validation_v2/per_query.jsonl`);
2. load: fixed first-N validation queries without labels, methods {fast} and
   {fast, var_ce}, client concurrency 1 and 4; client-side p50/p95/mean and throughput.

Only aggregates are written (no benchmark text). Run:
`uv run --frozen python experiments/service_benchmark.py --output <new.json> [--device mps]`.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest

URL = "http://127.0.0.1:8000"
CANDIDATES = Path("artifacts/r2b/full_v3/candidates_e5_ft_hybrid.jsonl")
VAR_PER_QUERY = Path("artifacts/var_ce/validation_v2/per_query.jsonl")


def call(method: str, path: str, body=None, timeout: float = 120.0):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        URL + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read())
    return payload, (time.perf_counter() - started) * 1000


def wait_ready(limit: float = 900.0) -> tuple[dict, float]:
    started = time.time()
    while time.time() - started < limit:
        try:
            health, _ = call("GET", "/api/health", timeout=5)
            if health["status"] == "ready":
                return health, time.time() - started
            if health["status"] == "failed":
                raise SystemExit(f"engine failed: {health['stage']}")
        except OSError:
            pass
        time.sleep(1)
    raise SystemExit("service did not become ready")


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def summary(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean_ms": statistics.fmean(values),
        "p50_ms": percentile(values, 0.5),
        "p95_ms": percentile(values, 0.95),
        "max_ms": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--load-queries", type=int, default=150)
    args = parser.parse_args()

    records = {r.index: r for r in load_archive_records(DEFAULT_ARCHIVE)}
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    validation = split.query_ids("validation")
    research_fast = {
        row["query_id"]: row["ranking"]
        for row in map(json.loads, CANDIDATES.read_text().splitlines())
    }
    research_var = {
        row["query_id"]: row for row in map(json.loads, VAR_PER_QUERY.read_text().splitlines())
    }

    env = dict(os.environ, TP_DEVICE=args.device, TP_DB_URL="none")
    server = subprocess.Popen(
        [".venv/bin/temporalproof-serve"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        health, ready_seconds = wait_ready()
        for q in validation[:5]:  # warm-up, excluded from all statistics
            call(
                "POST",
                "/api/search",
                {
                    "query": records[q].query_ko,
                    "domain": "company_policies",
                    "methods": ["fast", "var_ce"],
                },
            )

        parity_latency, stages, top50_equal, ndcg_equal = [], {}, 0, {"fast": 0, "var_ce": 0}
        means = {"fast": [], "var_ce": []}
        for q in validation:
            body = {
                "query": records[q].query_ko,
                "domain": "company_policies",
                "methods": ["fast", "var_ce"],
                "k": 50,
                "query_id": q,
            }
            out, ms = call("POST", "/api/search", body)
            parity_latency.append(ms)
            for stage, value in out["timings_ms"].items():
                stages.setdefault(stage, []).append(value)
            by_method = {r["method"]: r for r in out["results"]}
            served = [i["doc_id"] for i in by_method["fast"]["items"]]
            top50_equal += served == research_fast[q][:50]
            for method, key in (("fast", "fast"), ("var_ce", "var_ce_a0.25")):
                value = by_method[method]["metrics"]["ndcg_at_10"]
                means[method].append(value)
                ndcg_equal[method] += abs(value - research_var[q][key]["ndcg_at_10"]) < 1e-9

        load = {}
        sample = validation[: args.load_queries]
        for methods in (["fast"], ["fast", "var_ce"]):
            for concurrency in (1, 4):

                def one(q, methods=methods):
                    return call(
                        "POST",
                        "/api/search",
                        {
                            "query": records[q].query_ko,
                            "domain": "company_policies",
                            "methods": methods,
                            "k": 10,
                        },
                    )[1]

                started = time.perf_counter()
                with ThreadPoolExecutor(concurrency) as pool:
                    latencies = list(pool.map(one, sample))
                wall = time.perf_counter() - started
                load[f"{'+'.join(methods)}@{concurrency}"] = {
                    **summary(latencies),
                    "concurrency": concurrency,
                    "requests_per_second": len(sample) / wall,
                }
    finally:
        server.terminate()
        server.wait(timeout=30)

    import torch

    reference = {"fast": 0.34066420476933534, "var_ce": 0.3461157493680457}
    result = {
        "stage": "SVC",
        "environment": {
            "machine": platform.platform(),
            "processor": platform.processor(),
            "device": args.device,
            "torch": torch.__version__,
            "models": health["models"],
            "server": "uvicorn, 1 worker, inference serialised by a lock; client on the same host",
            "ready_seconds_with_cached_vectors": ready_seconds,
        },
        "parity": {
            "queries": len(validation),
            "fast_top50_identical_to_r2b_candidates": top50_equal,
            "ndcg_at_10_identical_per_query": ndcg_equal,
            "mean_ndcg_at_10": {m: statistics.fmean(v) for m, v in means.items()},
            "reference_mean_ndcg_at_10": reference,
            "reference": "experiments/results/var_ce_validation_v2.json (CE on CPU)",
            "client_latency": summary(parity_latency),
            "server_stage_mean_ms": {s: statistics.fmean(v) for s, v in stages.items()},
        },
        "load": load,
        "note": "single local host; not an SLO; validation queries only, no test data",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {
                "parity": {
                    k: v for k, v in result["parity"].items() if k != "server_stage_mean_ms"
                },
                "load": {
                    k: {m: round(v[m], 1) for m in ("p50_ms", "p95_ms", "requests_per_second")}
                    for k, v in load.items()
                },
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
