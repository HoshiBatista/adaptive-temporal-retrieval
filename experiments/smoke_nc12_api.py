"""Bounded real-CUDA service readiness/method smoke; no relevance evaluation."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import run_nc11_api as client

from temporalproof.data.source import DEFAULT_ARCHIVE
from temporalproof.data.splits import DEFAULT_SPLIT
from temporalproof.evaluation.baseline import source_snapshot


def main():
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        raise ValueError("commit before CUDA smoke")
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    ).strip()
    if busy:
        raise ValueError("GPU occupied")
    root = Path("artifacts/nc12_api_smoke_v1")
    root.mkdir(exist_ok=False)
    env = os.environ | {
        "TP_DEVICE": "cuda",
        "TP_PIPELINE_MANIFEST": "configs/experiments/nc12_service_pipeline.json",
        "TP_NC12_API_ROOT": str(root),
        "TP_DOMAINS": "company_policies",
        "TP_DB_URL": "none",
        "TP_CACHE_DIR": "artifacts/nc12_service_cache",
        "TP_ARCHIVE": str(DEFAULT_ARCHIVE),
        "TP_SPLIT": str(DEFAULT_SPLIT),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    started = time.monotonic()
    with (root / "server.log").open("x") as log:
        server = subprocess.Popen(
            [sys.executable, "-u", "experiments/run_nc12_api.py", "--serve"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            while time.monotonic() - started < 600:
                if server.poll() is not None:
                    raise ValueError("smoke server exited")
                try:
                    health = client.request("/api/health")
                    if health["status"] == "failed":
                        raise ValueError("smoke server failed")
                    if health["status"] == "ready":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("smoke startup deadline")
            startup = time.monotonic() - started
            examples = client.request("/api/domains/company_policies/examples?limit=3&seed=1729")
            methods = ("fast", "global_fused", "var_ce", "adaptive", "margin_rule", "random_route")
            checks = []
            for example in examples:
                for method in methods:
                    value = client.request(
                        "/api/search",
                        {
                            "query": example["query"],
                            "domain": "company_policies",
                            "methods": [method],
                        },
                    )
                    if value["gold"] is not None or value["results"][0]["metrics"] is not None:
                        raise ValueError("smoke must not compute relevance metrics")
                    route = value["routing"].get(method)
                    if route is not None and value["ce_pairs"] != route["required_ce_pairs"]:
                        raise ValueError("actual routed CE work mismatch")
                    checks.append({"method": method, "ce_pairs": value["ce_pairs"], "route": route})
            output = {
                "scope": "real CUDA readiness/method smoke; no retrieval quality metrics",
                "source": source,
                "startup_seconds": startup,
                "profiles": json.loads((root / "profiles.json").read_text()),
                "health": health,
                "requests": checks,
            }
            Path("experiments/results/nc12_api_smoke_v1.json").write_text(
                json.dumps(output, indent=2) + "\n"
            )
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
