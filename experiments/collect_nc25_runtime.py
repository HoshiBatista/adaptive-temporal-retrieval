"""Measure fresh GPU CE-stage operations for all three frozen depth policies."""

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import run_nc25_depth as study

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.selective_latency import selective_fusion
from temporalproof.retrieval.portable_device import device_profile
from temporalproof.service.deployment import FrozenPipeline
from temporalproof.service.loader import _Reranker

ROOT = Path("artifacts/nc25_runtime_v1")
EXPORT = Path("experiments/results/nc25_runtime_v1.json")


def main():
    if ROOT.exists():
        raise ValueError("new runtime root required")
    plan, _, rows = study.prior.inputs()
    frozen = study.prior.old.pilot.read(study.ROOT / "frozen.json")
    for name, digest in frozen["hashes"].items():
        if sha256_file(Path(name)) != digest:
            raise ValueError("frozen study drift")
    ROOT.mkdir()
    started = time.perf_counter()
    deployment = FrozenPipeline.model_validate_json(study.prior.old.pilot.PIPELINE.read_text())
    docs = study.prior.old.pilot.documents()
    _, queries = study.prior.old.pilot.projected_inputs(set(plan["score_ids"]))
    ce = _Reranker(None, "cuda", deployment)
    torch = ce.model.torch
    torch.cuda.synchronize()
    fast = rows[0]["rankings"]["fast"]
    ce.score(queries[rows[0]["query_id"]].strip(), [docs[d].text for d in fast[:100]])
    torch.cuda.synchronize()
    startup = time.perf_counter() - started
    torch.cuda.reset_peak_memory_stats()
    policies = ["adaptive", "binary", "fixed25"]
    records = []
    with (ROOT / "traces.jsonl").open("x") as stream:
        for sweep in range(2):
            for i, r in enumerate(rows):
                order = policies[i % 3 :] + policies[: i % 3]
                if sweep:
                    order = order[::-1]
                fast = r["rankings"]["fast"]
                q = r["query_id"]
                for name in order:
                    j = 2 if name == "fixed25" else frozen["decisions"][name][i]
                    k = int(study.DEPTHS[j])
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    logits = (
                        ce.score(queries[q].strip(), [docs[d].text for d in fast[:k]]) if k else []
                    )
                    ranking = (
                        selective_fusion(fast, dict(zip(fast[:k], logits, strict=True)), k)
                        if k
                        else fast
                    )
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - t
                    old = {d: r["ce_logits"][str(d)] for d in fast[:k]}
                    expected = selective_fusion(fast, old, k) if k else fast
                    row = {
                        "sweep": sweep,
                        "query_id": q,
                        "policy": name,
                        "k": k,
                        "seconds": elapsed,
                        "ranking": ranking,
                        "logits": list(map(float, logits)),
                        "rank_parity": ranking == expected,
                        "max_logit_diff": max(
                            [abs(float(v) - old[d]) for d, v in zip(fast[:k], logits, strict=True)],
                            default=0,
                        ),
                    }
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    records.append(row)
                if (i + 1) % 100 == 0:
                    print(json.dumps({"sweep": sweep, "queries": i + 1}), flush=True)
    result = {
        "state": "finished",
        "operations": len(records),
        "query_count": len(rows),
        "sweeps": 2,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": sha256_file(Path(__file__)),
        "protocol_sha256": sha256_file(Path("docs/nc25_runtime_protocol_ru.md")),
        "frozen_sha256": sha256_file(study.ROOT / "frozen.json"),
        "traces_sha256": sha256_file(ROOT / "traces.jsonl"),
        "startup_including_warmup_seconds": startup,
        "hardware": device_profile(torch, "cuda"),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "scope": "CE tokenization/scoring/fusion only, precomputed retrieval and batch routing",
        "policies": {},
    }
    for name in policies:
        rs = [r for r in records if r["policy"] == name]
        result["policies"][name] = {
            "operations": len(rs),
            "actual_ce_pairs": sum(r["k"] for r in rs),
            "p50_seconds": float(np.median([r["seconds"] for r in rs])),
            "p95_seconds": float(np.quantile([r["seconds"] for r in rs], 0.95)),
            "total_stage_seconds": sum(r["seconds"] for r in rs),
            "rank_parity_cases": sum(r["rank_parity"] for r in rs),
            "max_logit_diff": max(r["max_logit_diff"] for r in rs),
        }
    study.prior.old.pilot.write_new(ROOT / "terminal.json", result)
    study.prior.old.pilot.write_new(EXPORT, result)
    print(json.dumps(result["policies"]), flush=True)


if __name__ == "__main__":
    main()
