"""CPU replay/aggregate export for GFL1; never runs a model or opens test447 qrels."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.dense_finetune import metrics
from temporalproof.evaluation.pilot import read_rows
from temporalproof.evaluation.rerank_finetune import latency_summary

MODES = ("fast", "full_ce", "var_ce", "family_router", "density_rule", "global_fused")


def verify(summary, rows, gold, cached, fc):
    """Reject missing/duplicate requests, candidate drift and unreproducible aggregates."""
    expected = {(q, mode) for q in gold for mode in MODES}
    keys = [(r["query_id"], r["method"]) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("request coverage/uniqueness mismatch")
    if summary["query_count"] != len(gold) or set(summary["methods"]) != set(MODES):
        raise ValueError("summary coverage mismatch")
    indexed = dict(zip(keys, rows, strict=True))
    for q in gold:
        fast = indexed[q, "fast"]["fast_ranking"]
        for mode in MODES:
            row = indexed[q, mode]
            if row["fast_ranking"] != fast:
                raise ValueError("cross-method candidate mismatch")
            if set(row["ranking"]) != set(fast) or len(row["ranking"]) != len(fast):
                raise ValueError("candidate membership changed")
            if not np.isfinite(row["seconds"]) or row["seconds"] <= 0:
                raise ValueError("nonpositive/nonfinite latency")
            if mode == "global_fused" and row["pairs"] != 100:
                raise ValueError("global fusion must score head100")
            if mode == "fast" and (row["pairs"] or row["routed"]):
                raise ValueError("fast path invoked CE")
    parity = {}
    for mode in MODES:
        subset = [indexed[q, mode] for q in sorted(gold)]
        scores = [metrics(r["ranking"], gold[r["query_id"]]) for r in subset]
        replay = {
            "latency": latency_summary([r["seconds"] for r in subset]),
            "sequential_requests_per_second": len(subset) / sum(r["seconds"] for r in subset),
            "routed_fraction": float(np.mean([r["routed"] for r in subset])),
            "mean_pairs": float(np.mean([r["pairs"] for r in subset])),
            "quality": {key: float(np.mean([s[key] for s in scores])) for key in scores[0]},
            "cached_batch64_candidate_mismatches": sum(
                r["fast_ranking"] != cached[r["query_id"]] for r in subset
            ),
        }
        if replay != summary["methods"][mode]:
            raise ValueError(f"aggregate replay mismatch: {mode}")
        if mode in ("fast", "var_ce", "global_fused"):
            parity[mode] = {
                "fc_validation_top100_rank_mismatches": sum(
                    r["ranking"][:100] != fc[r["query_id"]][mode] for r in subset
                ),
                "fc_validation_top10_rank_mismatches": sum(
                    r["ranking"][:10] != fc[r["query_id"]][mode][:10] for r in subset
                ),
            }
    return {"all_request_aggregates_replayed": True, "requests": len(rows), "fc_parity": parity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary_path = args.run_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    if not summary["include_global_fused"] or summary["concurrency"] != 1:
        raise ValueError("not a GFL1 sweep")
    if summary["protocol_sha256"] != sha256_file(Path("docs/global_fusion_latency_protocol.md")):
        raise ValueError("protocol drift")
    spec = importlib.util.spec_from_file_location(
        "followup_verifier", Path(__file__).with_name("verify_cuda_followup.py")
    )
    provenance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provenance)
    if summary["source"]["git_dirty"]:
        raise ValueError("benchmark source was not committed")
    if (
        provenance.git_source_digest(summary["source"]["git_commit"])
        != summary["source_snapshot_sha256"]
    ):
        raise ValueError("benchmark Git source snapshot mismatch")
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    ids = set(split.query_ids("validation"))
    if len(ids) != 495:
        raise ValueError("expected validation495")
    gold = {
        r.index: set(r.gold_docs_final_global)
        for r in load_archive_records(DEFAULT_ARCHIVE)
        if r.index in ids
    }
    cached = {
        r["query_id"]: r["ranking"]
        for r in read_rows(Path(summary["config"]["r2b_run"]) / "candidates_e5_ft_hybrid.jsonl")
    }
    fc_root = Path("artifacts/cuda_20261201/final_cuda_v1/validation")
    fc_summary = json.loads((fc_root / "summary.json").read_text())
    if fc_summary != json.loads(
        Path("experiments/results/final_cuda_v1/validation.json").read_text()
    ):
        raise ValueError("FC validation summary differs from committed evidence")
    for name in ("r2b", "r3"):
        if summary["checkpoint_sha256"][name] != fc_summary["models"][f"{name}_checkpoint_sha256"]:
            raise ValueError("FC checkpoint mismatch")
    if sha256_file(fc_root / "predictions.jsonl") != fc_summary["predictions_sha256"]:
        raise ValueError("FC raw prediction hash mismatch")
    cfg = summary["config"]
    if (cfg["var_alpha"], cfg["rerank_depth"], cfg["seed"]) != (0.25, 100, 1729):
        raise ValueError("global method drift")
    fc = {r["query_id"]: r for r in read_rows(fc_root / "predictions.jsonl")}
    verification = verify(summary, read_rows(args.run_dir / "predictions.jsonl"), gold, cached, fc)
    export = {
        "stage": "GFL1",
        "summary": summary,
        "verification": verification,
        "raw_sha256": {
            name: sha256_file(args.run_dir / name) for name in ("summary.json", "predictions.jsonl")
        },
        "fc_validation_predictions_sha256": sha256_file(fc_root / "predictions.jsonl"),
        "scope": "aggregate export only; no text, raw rankings or test447 reevaluation",
    }
    with args.output.open("x") as stream:
        json.dump(export, stream, indent=2)
        stream.write("\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
