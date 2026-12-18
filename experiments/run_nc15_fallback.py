"""Freeze label-free support decisions before replaying already observed metric caches."""

import argparse
import json
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from nc15_support import decide, fit_guard

from temporalproof.data.source import DEFAULT_ARCHIVE, MEMBER, sha256_file, verify_archive
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.transfer_t1 import grouped_interval_at

ROOT = Path("artifacts/nc15_fallback_v1")
EXPORT = Path("experiments/results/nc15_fallback_v1.json")
PROTOCOL = Path("docs/nc15_bounded_protocol.md")
COMPANY = Path("artifacts/cuda_20261201/r2b_full_v1")
EXTERNAL = Path("artifacts/nc13_external_safe_v1")
MANIFEST = Path("configs/datasets/nc9_tempo_sources_v1.json")
GROUPS = Path("artifacts/research_nc9_20261210/tempo_group_plan.json")
VERIFICATION = Path("experiments/results/nc13r_external_verification_v1.json")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_new(path, value):
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def queries():
    """Never decode test447 records, even to construct an intermediate typed dataset."""
    verify_archive(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    allowed = set(split.query_ids("train")) | set(split.query_ids("validation"))
    lookup = {}
    with zipfile.ZipFile(DEFAULT_ARCHIVE) as archive, archive.open(MEMBER) as stream:
        for line in stream:
            match = re.search(rb'"index"\s*:\s*(\d+)', line)
            if match is None:
                raise ValueError("record ID unavailable before QA decode")
            qid = int(match[1])
            if qid in allowed:
                lookup[qid] = json.loads(line)["query_ko"]
    if set(lookup) != allowed:
        raise ValueError("Company train/validation query coverage drift")
    return split, lookup


def prepare():
    import pyarrow.parquet as pq

    if ROOT.exists():
        raise ValueError("refusing to overwrite frozen pilot")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("commit pilot implementation before freezing decisions")
    split, lookup = queries()
    train_groups = {q: str(min(g)) for g in split.groups["train"] for q in g}
    model = fit_guard({q: lookup[q] for q in train_groups}, train_groups)
    decisions = {
        "company_validation": [
            {"query_id": q, "group": f"company:{min(g)}", **decide(lookup[q], model)}
            for g in split.groups["validation"]
            for q in g
        ]
    }
    manifest = read(MANIFEST)
    raw = Path("data/raw/tempo") / manifest["revision"]
    plan = read(Path("configs/experiments/nc9_external_v1.json"))
    if sha256_file(GROUPS) != plan["group_plan_sha256"]:
        raise ValueError("external grouping drift")
    grouped = {
        (r["domain"], r["query_id"]): r["group"] for r in read(GROUPS)["queries"] if r["eligible"]
    }
    inputs = [
        DEFAULT_ARCHIVE,
        DEFAULT_SPLIT,
        MANIFEST,
        GROUPS,
        VERIFICATION,
        PROTOCOL,
        Path(__file__),
        Path("experiments/nc15_support.py"),
        COMPANY / "summary.json",
        COMPANY / "validation_per_query.jsonl",
        Path("experiments/results/cuda_20261201/r2b_full.json"),
        EXTERNAL / "status.json",
    ]
    for domain in manifest["domains"]:
        path = raw / f"examples/{domain}.parquet"
        expected = next(
            f["sha256"] for f in manifest["files"] if f["path"] == f"examples/{domain}.parquet"
        )
        if sha256_file(path) != expected:
            raise ValueError("external original input drift")
        # Deliberately project only query ID/text; do not load gold columns here.
        text_rows = pq.read_table(path, columns=["id", "query"]).to_pylist()
        decisions[domain] = [
            {"query_id": r["id"], "group": grouped[domain, r["id"]], **decide(r["query"], model)}
            for r in text_rows
            if (domain, r["id"]) in grouped
        ]
        inputs.extend(
            [
                path,
                EXTERNAL / domain / "summary.json",
                EXTERNAL / domain / "outcomes.jsonl",
                EXTERNAL / domain / "rankings.jsonl",
                EXTERNAL / domain / "document_ids.json",
            ]
        )
    ROOT.mkdir()
    write_new(ROOT / "model.json", model)
    write_new(ROOT / "decisions.json", decisions)
    inputs.extend([ROOT / "model.json", ROOT / "decisions.json"])
    write_new(
        ROOT / "frozen.json",
        {
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "hashes": {str(p): sha256_file(p) for p in inputs},
            "metric_caches_read_during_prepare": False,
            "relevance_labels_used_to_fit_or_decide": False,
            "test447_records_decoded": False,
        },
    )
    print(
        json.dumps(
            {
                "frozen_queries": {d: len(v) for d, v in decisions.items()},
                "train_fit": len(model["fit_ids"]),
                "train_calibration": len(model["calibration_ids"]),
            }
        )
    )


def describe(decisions, quality):
    if set(quality) != {d["query_id"] for d in decisions}:
        raise ValueError("decision/outcome coverage mismatch")
    groups = [d["group"] for d in decisions]
    use = np.array([d["tuned"] for d in decisions])
    script = np.array([d["script_tuned"] for d in decisions])
    metrics, primary = {}, {}
    for metric in ("ndcg_at_10", "recall_at_10", "recall_at_100"):
        zero = np.array([quality[d["query_id"]]["zero"][metric] for d in decisions])
        tuned = np.array([quality[d["query_id"]]["tuned"][metric] for d in decisions])
        arms = {
            "always_zero": zero,
            "always_tuned": tuned,
            "fallback": np.where(use, tuned, zero),
            "script_control": np.where(script, tuned, zero),
            "random_same_fraction_expectation": use.mean() * tuned + (1 - use.mean()) * zero,
        }
        metrics[metric] = {k: float(v.mean()) for k, v in arms.items()}
        if metric == "ndcg_at_10":
            for control in ("always_zero", "always_tuned", "random_same_fraction_expectation"):
                delta = arms["fallback"] - arms[control]
                primary[control] = {
                    "delta": float(delta.mean()),
                    "exploratory_interval_95": grouped_interval_at(delta, groups, 1729, 2000, 0.95),
                    "gains_losses_ties": [
                        int((delta > 1e-12).sum()),
                        int((delta < -1e-12).sum()),
                        int((abs(delta) <= 1e-12).sum()),
                    ],
                }
    return {
        "queries": len(decisions),
        "groups": len(set(groups)),
        "tuned_queries": int(use.sum()),
        "script_tuned_queries": int(script.sum()),
        "metrics": metrics,
        "fallback_contrasts": primary,
    }


def evaluate():
    import pyarrow.parquet as pq

    frozen = read(ROOT / "frozen.json")
    for path, digest in frozen["hashes"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError(f"frozen input drift: {path}")
    # Outcomes are accessed only after all query-only decisions have been persisted.
    decisions, model = read(ROOT / "decisions.json"), read(ROOT / "model.json")
    public = read(Path("experiments/results/cuda_20261201/r2b_full.json"))
    summary = read(COMPANY / "summary.json")
    if public["source_summary_sha256"] != sha256_file(COMPANY / "summary.json"):
        raise ValueError("Company historical summary pin mismatch")
    company = {
        r["query_id"]: {"zero": r["e5_zero_shot_hybrid"], "tuned": r["e5_ft_hybrid"]}
        for r in rows(COMPANY / "validation_per_query.jsonl")
    }
    for name, old in (("zero", "e5_zero_shot_hybrid"), ("tuned", "e5_ft_hybrid")):
        for metric in ("ndcg_at_10", "recall_at_10", "recall_at_100"):
            actual = np.mean([r[name][metric] for r in company.values()])
            if abs(actual - summary["results"]["validation"]["means"][old][metric]) > 1e-12:
                raise ValueError("Company historical means mismatch")
    result = {"company_validation": describe(decisions["company_validation"], company)}
    checked = read(VERIFICATION)
    if sha256_file(EXTERNAL / "status.json") != checked["terminal_sha256"]:
        raise ValueError("external terminal pin drift")
    manifest = read(MANIFEST)
    raw = Path("data/raw/tempo") / manifest["revision"]
    pooled_decisions, pooled_quality = [], {}
    for domain in manifest["domains"]:
        path = EXTERNAL / domain
        check = checked["checks"]["completed_domains_verified"][domain]
        if sha256_file(path / "summary.json") != check["summary_sha256"]:
            raise ValueError("verified external summary drift")
        summary_domain = read(path / "summary.json")
        for name in ("outcomes.jsonl", "rankings.jsonl", "document_ids.json"):
            if sha256_file(path / name) != summary_domain["hashes"][name]:
                raise ValueError("verified external trace drift")
        lookup = {d: i for i, d in enumerate(read(path / "document_ids.json"))}
        gold = {
            r["id"]: {lookup[d] for d in r["gold_ids"]}
            for r in pq.read_table(raw / f"examples/{domain}.parquet").to_pylist()
        }
        measured = {r["query_id"]: r["quality"] for r in rows(path / "outcomes.jsonl")}
        quality = {}
        for r in rows(path / "rankings.jsonl"):
            q = r["query_id"]
            quality[q] = {}
            for name in ("zero", "tuned"):
                ranking = r["rankings"][name + "_hybrid"]
                values = {
                    "ndcg_at_10": ndcg_at_k(ranking, gold[q], 10),
                    "recall_at_10": recall_at_k(ranking, gold[q], 10),
                    "recall_at_100": recall_at_k(ranking, gold[q], 100),
                }
                if any(
                    abs(v - measured[q][name + "_hybrid"][k]) > 1e-12 for k, v in values.items()
                ):
                    raise ValueError("original external gold/rank replay mismatch")
                quality[q][name] = values
        result[domain] = describe(decisions[domain], quality)
        for d in decisions[domain]:
            key = domain + ":" + d["query_id"]
            pooled_decisions.append({**d, "query_id": key})
            pooled_quality[key] = quality[d["query_id"]]
    result["external_pooled_descriptive"] = describe(pooled_decisions, pooled_quality)
    return {
        "stage": "NC15_RETROSPECTIVE_SUPPORT_FALLBACK",
        "source_commit": frozen["git_commit"],
        "frozen_manifest_sha256": sha256_file(ROOT / "frozen.json"),
        "train_fit_queries": len(model["fit_ids"]),
        "train_calibration_queries": len(model["calibration_ids"]),
        "threshold": model["threshold"],
        "dominant_script": model["dominant_script"],
        "domains": result,
        "new_model_inference_or_latency_measured": False,
        "fresh_confirmatory_evaluation": False,
        "company_cached_metrics_replay": "means and hashes; zero rankings unavailable here",
        "external_replay": "verified rank traces -> original gold -> per-query metrics",
        "recipe_caveat": (
            "Company c1e1 checkpoint/Kiwi; external fcad checkpoint/BM25S. "
            "No joint primary contrast."
        ),
        "warning": "Previously exposed outcomes; no causal language or novelty claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    result = evaluate()
    if args.verify:
        if result != read(EXPORT):
            raise ValueError("fallback result replay mismatch")
        print("NC15 fallback source/gold/metrics replay passed")
    else:
        write_new(EXPORT, result)
        print(json.dumps({d: r["metrics"]["ndcg_at_10"] for d, r in result["domains"].items()}))


if __name__ == "__main__":
    main()
