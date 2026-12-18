"""One actual CUDA HTTP workload with fixed policy/checkpoints and offline analysis."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import run_nc11_api as bench
from nc9_analysis import contrast

from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest


def configure():
    bench.ROOT = Path(os.environ.get("TP_NC12_API_ROOT", "artifacts/nc12_api_v1"))
    bench.EXTERNAL = Path("artifacts/nc12_external_v1/status.json")
    bench.EXPORT = Path("experiments/results/nc12_api_v1.json")
    bench.ENTRYPOINT = Path(__file__)
    bench.PROTOCOL = Path("docs/nc12_protocol.md")
    bench.METHODS = ("fast", "global_fused", "var_ce", "adaptive", "margin_rule", "random_route")
    bench.ENVIRONMENT = {
        "TP_PIPELINE_MANIFEST": "configs/experiments/nc12_service_pipeline.json",
        "TP_CACHE_DIR": "artifacts/nc12_service_cache",
    }


def analyze():
    out = json.loads(bench.EXPORT.read_text())
    replay = bench.verify_saved(out)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    group_of = {q: i for i, group in enumerate(split.groups["validation"]) for q in group}
    groups = [str(group_of[q]) for q in out["query_ids"]]
    rows = {m: json.loads((bench.ROOT / f"{m}_c1.json").read_text()) for m in bench.METHODS}
    quality = {
        m: np.array([r["metrics"]["ndcg_at_10"] for r in trace]) for m, trace in rows.items()
    }
    fraction = float(np.mean([r["routing"]["deep"] for r in rows["adaptive"]]))
    expected = quality["fast"] + fraction * (quality["global_fused"] - quality["fast"])
    out["analysis"] = {
        "scope": "previously observed Company validation, not fresh confirmation",
        "queries": len(groups),
        "groups": len(set(groups)),
        "replay": replay,
        "primary_adaptive_minus_same_fraction_random": contrast(
            quality["adaptive"], expected, groups, 1
        ),
        "same_fraction_random_expected_ndcg": float(expected.mean()),
        "policies": {
            m: {
                "ndcg_at_10": float(values.mean()),
                "losing_more_than_005_vs_fast": int((values - quality["fast"] < -0.05).sum()),
                "deep_fraction": float(np.mean([r["routing"]["deep"] for r in rows[m]]))
                if m in ("adaptive", "margin_rule", "random_route")
                else None,
            }
            for m, values in quality.items()
        },
        "cost_scope": "real independent HTTP workloads; random actual fractions can differ",
        "native_valid_time_established": False,
    }
    bench.EXPORT.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    configure()
    if sys.argv[1:] == ["--serve"]:
        bench.serve()
    elif sys.argv[1:] == ["--verify"]:
        print(bench.verify_saved(json.loads(bench.EXPORT.read_text())))
    else:
        bench.main()
        analyze()
