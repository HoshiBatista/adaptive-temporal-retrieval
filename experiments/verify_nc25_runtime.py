"""CPU replay of saved GPU CE-stage timing traces and frozen allocations."""

import json
from pathlib import Path

import numpy as np
import run_nc25_depth as study
from collect_nc25_runtime import EXPORT, ROOT

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.selective_latency import selective_fusion


def verify():
    terminal = study.prior.old.pilot.read(EXPORT)
    if terminal != study.prior.old.pilot.read(ROOT / "terminal.json"):
        raise ValueError("terminal differs")
    for key, path in [
        ("script_sha256", Path("experiments/collect_nc25_runtime.py")),
        ("protocol_sha256", Path("docs/nc25_runtime_protocol_ru.md")),
        ("frozen_sha256", study.ROOT / "frozen.json"),
        ("traces_sha256", ROOT / "traces.jsonl"),
    ]:
        if terminal[key] != sha256_file(path):
            raise ValueError("runtime provenance drift")
    _, _, rows = study.prior.inputs()
    frozen = study.prior.old.pilot.read(study.ROOT / "frozen.json")
    traces = study.prior.old.pilot.rows(ROOT / "traces.jsonl")
    assert len(traces) == 2448
    seen = set()
    for t in traces:
        q = t["query_id"]
        i = next(i for i, r in enumerate(rows) if r["query_id"] == q)
        key = (t["sweep"], q, t["policy"])
        if key in seen or t["sweep"] not in (0, 1):
            raise ValueError("duplicate/sweep drift")
        seen.add(key)
        k = (
            25
            if t["policy"] == "fixed25"
            else int(study.DEPTHS[frozen["decisions"][t["policy"]][i]])
        )
        if t["k"] != k or not np.isfinite(t["seconds"]) or t["seconds"] < 0:
            raise ValueError("allocation/time drift")
        fast = rows[i]["rankings"]["fast"]
        ranking = (
            selective_fusion(fast, dict(zip(fast[:k], t["logits"], strict=True)), k) if k else fast
        )
        old = {d: rows[i]["ce_logits"][str(d)] for d in fast[:k]}
        expected = selective_fusion(fast, old, k) if k else fast
        diff = max([abs(v - old[d]) for d, v in zip(fast[:k], t["logits"], strict=True)], default=0)
        if (
            ranking != t["ranking"]
            or (ranking == expected) != t["rank_parity"]
            or diff != t["max_logit_diff"]
        ):
            raise ValueError("rank/logit replay drift")
    for name, p in terminal["policies"].items():
        rs = [r for r in traces if r["policy"] == name]
        expected = {
            "operations": len(rs),
            "actual_ce_pairs": sum(r["k"] for r in rs),
            "p50_seconds": float(np.median([r["seconds"] for r in rs])),
            "p95_seconds": float(np.quantile([r["seconds"] for r in rs], 0.95)),
            "total_stage_seconds": sum(r["seconds"] for r in rs),
            "rank_parity_cases": sum(r["rank_parity"] for r in rs),
            "max_logit_diff": max(r["max_logit_diff"] for r in rs),
        }
        if p != expected or p["actual_ce_pairs"] != 20400:
            raise ValueError("aggregate/budget drift")
    return {"state": "passed", "operations": len(traces), "policies": terminal["policies"]}


if __name__ == "__main__":
    print(json.dumps(verify()))
