"""Verify upstream nested fits and export aggregate results plus a readable report."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import _write_json
from temporalproof.evaluation.nested_router import evaluate_policies, load_fold
from temporalproof.evaluation.pilot import read_rows
from temporalproof.training.nested_plan import NestedConfig, load_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output exists")
    config = NestedConfig.model_validate_json(args.config.read_text())
    plan = load_plan(config)
    root = Path(config.root)
    state = json.loads((root / "queue/status.json").read_text())
    required = [
        "prepare",
        "inner0",
        "inner1",
        "inner2",
        "inner3",
        "router_fit",
        "outer",
        "evaluation",
    ]
    jobs = {j["name"]: j for j in state["jobs"]}
    summaries = {}
    for name in required:
        job = jobs[name]
        if job["state"] != "finished" or job["exit_code"] != 0:
            raise ValueError("unfinished upstream job")
        path = root / name / "summary.json"
        if sha256_file(path) != job["summary_sha256"]:
            raise ValueError("queue summary hash mismatch")
        summary = json.loads(path.read_text())
        if summary["new_validation_transfer_test_inference"] or summary[
            "config_sha256"
        ] != sha256_file(args.config):
            raise ValueError("configuration/scope drift")
        if summary["source_snapshot_sha256"] != state["source_snapshot_sha256"]:
            raise ValueError("source drift")
        summaries[name] = summary
    inner_ids = []
    for fold in plan["folds"]:
        rows, s = load_fold(config, plan, fold["name"])
        if fold["name"] != "outer":
            inner_ids.extend(r["query_id"] for r in rows)
        if sha256_file(root / fold["name"] / "predictions.jsonl") != s["predictions_sha256"]:
            raise ValueError("predictions changed")
        if not (len(s["r2b_epochs"]) == 3 and len(s["r3_epochs"]) == 2):
            raise ValueError("frozen epoch schedule changed")
    if sorted(inner_ids) != plan["router_fit_ids"]:
        raise ValueError("inner target coverage differs")
    model_path = root / "router_fit/router_model.json"
    models = json.loads(model_path.read_text())
    if (
        sha256_file(model_path) != summaries["router_fit"]["router_sha256"]
        or sha256_file(model_path) != summaries["outer"]["router_sha256"]
    ):
        raise ValueError("router freeze mismatch")
    rows = read_rows(root / "outer/outcomes.jsonl")
    replay = evaluate_policies(rows, models, config, plan)
    if any(replay[k] != summaries["evaluation"][k] for k in replay):
        raise ValueError("outer metric/decision/interval replay failed")
    public = Path("experiments/results/router_nested_cuda_v1")
    public.mkdir(parents=True, exist_ok=False)
    for name in ["router_fit", "evaluation"]:
        _write_json(
            public / (name + ".json"),
            {
                "summary": summaries[name],
                "source_summary_sha256": sha256_file(root / name / "summary.json"),
            },
        )
    # Fold manifests/loss histories contain no document/query text or neural weights.
    _write_json(
        public / "folds.json",
        {name: summaries[name] for name in ["inner0", "inner1", "inner2", "inner3", "outer"]},
    )
    manifest = {
        "stage": "NESTED_ROUTER_EXPORTED",
        "exported_utc": datetime.now(UTC).isoformat(),
        "preregistered_commit": state["git_commit"],
        "source_snapshot_sha256": state["source_snapshot_sha256"],
        "protocol_sha256": state["protocol_sha256"],
        "plan_sha256": config.plan_sha256,
        "config_sha256": sha256_file(args.config),
        "upstream_summary_sha256": {n: jobs[n]["summary_sha256"] for n in required},
        "outer_replay_verified": True,
        "new_validation_transfer_test_inference": False,
        "router_fit_queries": len(plan["router_fit_ids"]),
        "outer_queries": len(plan["outer_ids"]),
    }
    _write_json(public / "manifest.json", manifest)
    report = """# Train-only nested router evaluation

Procedural outer holdout408 queries; inner cross-fitted router targets1650 queries.
All Company data have historical exposure: this is not a pristine final test.
Each inner model pair starts from pinned base weights and excludes the outer groups.
Fixed3/2 epochs, no fold-score epoch selection. Router frozen before outer inference.
Global/family fusion alpha0.25, original candidate/truncation/temporal policies retained.

| Deep arm | Utility minus random at same calls | Utility minus density at same calls |
|---|---|---|
"""

    def cell(x):
        lo, hi = x["interval_adjusted"]
        return f"{x['delta']:+.6f} [{lo:+.6f},{hi:+.6f}]"

    for arm, contrasts in replay["primary"].items():
        report += (
            f"| {arm} | {cell(contrasts['vs_random_same_calls'])} | "
            f"{cell(contrasts['vs_density_matched_calls'])} |\n"
        )
    report += """
Primary budget0.25; group98.75% intervals adjust over four fixed primary comparisons.
Learned superiority for an arm requires both lower bounds positive. All budgets and
both deep arms are retained. Secondary logistic/gain/explicit-temporal-feature controls
and random references at matched expected CE cost are in the aggregate JSON. These
comparisons are exploratory; no global correction over the secondary curves.

Timings model selective incremental CE costs from offline outcomes; no complete request
or p95 service-latency claim. Equal calls are not equal elapsed cost. Cost model uses
only pre-deep features at inference; measured deep latency/gold enters offline targets
and evaluation only. CE score/gain/true relevance never enter the feature whitelist.
The no-temporal ablation removes explicit temporal metadata features, not date content
already represented by the encoder. Target models train on~60% of train versus80% for
the outer model: this covariate shift is disclosed, not hidden by recalibration.

No new validation495/test447/transfer inference, no dataset relabeling, no paid API or
model downloads. Frozen fit/outcome hashes and outer decisions/metrics/intervals passed
CPU replay. Neural weights, raw predictions/texts and detailed target rows remain ignored.
See `experiments/results/router_nested_cuda_v1/` and `router_nested_protocol.md`.
"""
    Path("docs/router_nested_report.md").write_text(report)
    args.output_dir.mkdir(parents=True)
    _write_json(args.output_dir / "summary.json", manifest)
    print("Nested evidence verified and aggregate report exported")


if __name__ == "__main__":
    main()
