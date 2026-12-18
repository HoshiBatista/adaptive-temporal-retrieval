"""Loopback HTTP latency for shipped methods; local CUDA server, no external GPU overlap."""

import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from temporalproof.data.source import DEFAULT_ARCHIVE, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k

ROOT = Path("artifacts/nc11_api_v1")
URL = "http://127.0.0.1:8767"
EXTERNAL = Path("artifacts/nc10_external_v1/status.json")
EXPORT = Path("experiments/results/nc11_api_v1.json")
ENTRYPOINT = Path(__file__)
PROTOCOL = Path("docs/nc11_completion_protocol.md")
METHODS = ("fast", "global_fused", "var_ce")
ENVIRONMENT = {}
REQUIRE_EXTERNAL = True


def dependency_gate(external):
    permitted = {"finished"} if REQUIRE_EXTERNAL else {"finished", "failed"}
    if external["state"] not in permitted:
        raise ValueError("external dependency blocks API benchmark")


def serve():
    import uvicorn

    from temporalproof.retrieval.portable_device import device_profile
    from temporalproof.service.api import create_app
    from temporalproof.service.loader import load_engine
    from temporalproof.service.settings import ServiceSettings

    settings = ServiceSettings.from_env()

    def load(progress):
        engine = load_engine(settings, progress)
        profiles = {}
        for name, wrapper in (("encoder", engine.encoder), ("reranker", engine.reranker)):
            if wrapper is None:
                raise ValueError("required neural model missing")
            model = wrapper.model
            profile = device_profile(model.torch, model.device)
            if profile["device"] != "cuda" or next(model.model.parameters()).device.type != "cuda":
                raise ValueError("model is not on CUDA")
            profiles[name] = {**profile, "weights_sha256": wrapper.weights_sha256}
        (ROOT / "profiles.json").write_text(json.dumps(profiles, indent=2) + "\n")
        return engine

    uvicorn.run(create_app(load, settings), host="127.0.0.1", port=8767, workers=1)


def request(path, body=None):
    raw = None if body is None else json.dumps(body).encode()
    with urlopen(
        Request(URL + path, data=raw, headers={"Content-Type": "application/json"}), timeout=30
    ) as r:
        return json.load(r)


def measure(call, queries, method, concurrency, deadline=None):
    def one(row):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("measurement deadline")
        start = time.perf_counter()
        value = call(
            "/api/search",
            {
                "domain": "company_policies",
                "query": row["query"],
                "query_id": row["query_id"],
                "methods": [method],
                "k": 10,
            },
        )
        if [r["method"] for r in value["results"]] != [method]:
            raise ValueError("method mismatch")
        return {
            "query_id": row["query_id"],
            "seconds": time.perf_counter() - start,
            "ce_pairs": value["ce_pairs"],
            "server_timings_ms": value["timings_ms"],
            "metrics": value["results"][0].get("metrics"),
            "ranking": [r["doc_id"] for r in value["results"][0].get("items", [])],
            "routing": value.get("routing", {}).get(method),
            "gold": value.get("gold"),
        }

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(one, queries))
    elapsed = time.perf_counter() - start
    seconds = [r["seconds"] for r in rows]
    return rows, {
        "requests": len(rows),
        "concurrency": concurrency,
        "wall_seconds": elapsed,
        "p50_ms": float(np.quantile(seconds, 0.5) * 1000),
        "p95_ms": float(np.quantile(seconds, 0.95) * 1000),
        "requests_per_second": len(rows) / elapsed,
        "mean_ce_pairs": float(np.mean([r["ce_pairs"] for r in rows])),
        "errors": 0,
    }


def verify_saved(out, root=None):
    root = ROOT if root is None else root
    expected = {f"{m}_c{c}.json" for m in METHODS for c in (1, 2)}
    if set(out["raw_trace_sha256"]) != expected:
        raise ValueError("trace coverage mismatch")
    if len(out["query_ids"]) != 100 or len(set(out["query_ids"])) != 100:
        raise ValueError("query coverage mismatch")
    for name in sorted(expected):
        path = root / name
        if sha256_file(path) != out["raw_trace_sha256"][name]:
            raise ValueError("trace hash mismatch")
        rows = json.loads(path.read_text())
        summary = out["methods"][path.stem]
        if [r["query_id"] for r in rows] != out["query_ids"] or summary["requests"] != len(rows):
            raise ValueError("request coverage mismatch")
        for row in rows:
            if row.get("gold") is not None:
                gold = set(row["gold"])
                for metric, function in (("ndcg_at_10", ndcg_at_k), ("recall_at_10", recall_at_k)):
                    if not np.isclose(
                        function(row["ranking"], gold, 10),
                        row["metrics"][metric],
                        atol=1e-12,
                        rtol=0,
                    ):
                        raise ValueError("HTTP quality replay mismatch")
            if (
                row.get("routing") is not None
                and row["ce_pairs"] != row["routing"]["required_ce_pairs"]
            ):
                raise ValueError("standalone routed CE execution mismatch")
        seconds = np.asarray([r["seconds"] for r in rows])
        if not np.isfinite(seconds).all() or (seconds <= 0).any():
            raise ValueError("invalid request duration")
        replay = {
            "p50_ms": float(np.quantile(seconds, 0.5) * 1000),
            "p95_ms": float(np.quantile(seconds, 0.95) * 1000),
            "requests_per_second": len(rows) / summary["wall_seconds"],
            "mean_ce_pairs": float(np.mean([r["ce_pairs"] for r in rows])),
        }
        if summary["errors"] or any(
            not np.isclose(v, summary[k], rtol=0, atol=1e-9) for k, v in replay.items()
        ):
            raise ValueError("HTTP aggregate replay mismatch")
    return {"requests_verified": 200 * len(METHODS), "method_workloads_verified": 2 * len(METHODS)}


def main():
    external = json.loads(EXTERNAL.read_text())
    dependency_gate(external)
    if subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    ).strip():
        raise ValueError("another GPU compute process is active")
    ROOT.mkdir(exist_ok=False)
    # Refuse to benchmark some unrelated service already bound to this port.
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8767))
    env = os.environ.copy()
    env.update(
        TP_DEVICE="cuda",
        TP_DOMAINS="company_policies",
        TP_R2B_RUN="artifacts/cuda_20261201/r2b_full_v1",
        TP_R3_RUN="artifacts/cuda_20261201/r3_full_v1",
        TP_CACHE_DIR="artifacts/nc11_service_cache",
        TP_DB_URL="none",
        TP_ARCHIVE=str(DEFAULT_ARCHIVE),
        TP_SPLIT=str(DEFAULT_SPLIT),
        TP_PIPELINE_MANIFEST="none",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    env.update(ENVIRONMENT)
    start = time.monotonic()
    with (ROOT / "server.log").open("x") as log:
        server = subprocess.Popen(
            [sys.executable, "-u", str(ENTRYPOINT), "--serve"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            while time.monotonic() - start < 600:
                if server.poll() is not None:
                    raise RuntimeError("API process exited")
                try:
                    health = request("/api/health")
                    if health["status"] == "failed":
                        raise RuntimeError("API loading failed")
                    if health["status"] == "ready":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("API startup deadline")
            startup = time.monotonic() - start
            profiles = json.loads((ROOT / "profiles.json").read_text())
            for name in ("encoder", "reranker"):
                if profiles[name]["weights_sha256"][:12] not in health["models"][name]:
                    raise ValueError("HTTP model identity mismatch")
            domains = request("/api/domains")
            methods = list(METHODS)
            if not set(methods) <= set(domains[0]["methods"]):
                raise ValueError("neural methods unavailable")
            queries = request("/api/domains/company_policies/examples?limit=100&seed=1729")
            if len(queries) != 100 or any(q["partition"] != "validation" for q in queries):
                raise ValueError("validation coverage mismatch")
            results = {}
            deadline = time.monotonic() + 1200
            for method in methods:
                for q in queries[:3]:
                    request(
                        "/api/search",
                        {"domain": "company_policies", "query": q["query"], "methods": [method]},
                    )
                for concurrency in (1, 2):
                    if time.monotonic() > deadline:
                        raise TimeoutError("measurement deadline")
                    rows, summary = measure(request, queries, method, concurrency, deadline)
                    if time.monotonic() > deadline:
                        raise TimeoutError("measurement deadline")
                    key = f"{method}_c{concurrency}"
                    (ROOT / f"{key}.json").write_text(json.dumps(rows))
                    results[key] = summary
            out = {
                "scope": "real loopback HTTP; closed-loop validation; shipped methods only",
                "device_configuration": "cuda",
                "external_gate_required": REQUIRE_EXTERNAL,
                "external_state_at_start": external,
                "profiles_at_ready": profiles,
                "source": source_snapshot(Path.cwd()),
                "runner_sha256": sha256_file(ENTRYPOINT),
                "helper_sha256": sha256_file(Path(__file__)),
                "protocol_sha256": sha256_file(PROTOCOL),
                "input_sha256": {
                    str(p): sha256_file(p)
                    for p in (
                        DEFAULT_ARCHIVE,
                        DEFAULT_SPLIT,
                        *(
                            [Path(env["TP_PIPELINE_MANIFEST"])]
                            if env["TP_PIPELINE_MANIFEST"] != "none"
                            else [
                                Path(env["TP_R2B_RUN"]) / "summary.json",
                                Path(env["TP_R3_RUN"]) / "summary.json",
                            ]
                        ),
                    )
                },
                "platform": platform.platform(),
                "query_ids": [q["query_id"] for q in queries],
                "raw_trace_sha256": {
                    p.name: sha256_file(p) for p in sorted(ROOT.glob("*_c*.json"))
                },
                "health": health,
                "startup_seconds": startup,
                "methods": results,
                "learned_router_HTTP_measured": "adaptive" in methods,
                "cold_cache_measured": False,
                "note": "request wall includes queueing and serialization; no WAN/browser claims",
            }
            verify_saved(out)
            EXPORT.write_text(json.dumps(out, indent=2) + "\n")
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    if sys.argv[1:] == ["--serve"]:
        serve()
    elif sys.argv[1:] == ["--verify"]:
        print(verify_saved(json.loads(EXPORT.read_text())))
    else:
        main()
