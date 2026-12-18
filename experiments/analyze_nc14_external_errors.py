"""Describe verified external failures without tuning or reading unverified domains."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k


def diagnose(fast, candidate, gold, head=100):
    if not gold or len(set(fast)) != len(fast) or len(set(candidate)) != len(candidate):
        raise ValueError("nonempty gold and unique rankings required")
    positive_head = len(set(fast[:head]) & gold)

    def dcg(n):
        return sum(1 / math.log2(i + 2) for i in range(min(10, n)))

    fast_quality = ndcg_at_k(fast, gold, 10)
    quality = ndcg_at_k(candidate, gold, 10)
    return {
        "fast_ndcg_at_10": fast_quality,
        "candidate_ndcg_at_10": quality,
        "delta": quality - fast_quality,
        "no_positive_pool": not bool(set(fast) & gold),
        "no_positive_head": positive_head == 0,
        "ideal_head_ndcg_at_10": dcg(positive_head) / dcg(len(gold)),
        "top10_positive_gained": not bool(set(fast[:10]) & gold)
        and bool(set(candidate[:10]) & gold),
        "top10_positive_lost": bool(set(fast[:10]) & gold) and not bool(set(candidate[:10]) & gold),
        "recall100_delta": recall_at_k(candidate, gold, 100) - recall_at_k(fast, gold, 100),
    }


def describe(rows):
    deltas = np.array([r["delta"] for r in rows])
    gain = sorted(
        (r for r in rows if r["delta"] > 1e-12), key=lambda r: (-r["delta"], r["query_id"])
    )
    harm = sorted(
        (r for r in rows if r["delta"] < -1e-12), key=lambda r: (r["delta"], r["query_id"])
    )
    return {
        "queries": len(rows),
        "mean_delta": float(deltas.mean()),
        "gains_regressions_ties": [len(gain), len(harm), int((abs(deltas) <= 1e-12).sum())],
        "no_positive_pool": sum(r["no_positive_pool"] for r in rows),
        "no_positive_head": sum(r["no_positive_head"] for r in rows),
        "mean_ideal_head_ndcg_at_10": float(np.mean([r["ideal_head_ndcg_at_10"] for r in rows])),
        "top10_positive_gained": sum(r["top10_positive_gained"] for r in rows),
        "top10_positive_lost": sum(r["top10_positive_lost"] for r in rows),
        "max_abs_recall100_delta": float(max(abs(r["recall100_delta"]) for r in rows)),
        "best_examples": gain[:5],
        "worst_examples": harm[:5],
    }


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-repo", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/results/nc14_external_errors_v1.json")
    )
    args = parser.parse_args()
    repo = args.evidence_repo
    verification = repo / "experiments/results/nc13r_external_verification_v1.json"
    checked = json.loads(verification.read_text())
    root = repo / "artifacts/nc13_external_safe_v1"
    if sha256_file(root / "status.json") != checked["terminal_sha256"]:
        raise ValueError("terminal status drift")
    manifest = json.loads((repo / "configs/datasets/nc9_tempo_sources_v1.json").read_text())
    raw = repo / "data/raw/tempo" / manifest["revision"]
    input_hashes = {str(verification.relative_to(repo)): sha256_file(verification)}
    results = {}
    for domain, check in checked["checks"]["completed_domains_verified"].items():
        path = root / domain
        summary = json.loads((path / "summary.json").read_text())
        if sha256_file(path / "summary.json") != check["summary_sha256"]:
            raise ValueError("verified domain drift")
        for name, digest in summary["hashes"].items():
            if sha256_file(path / name) != digest:
                raise ValueError("domain artifact drift")
        gold_path = raw / f"examples/{domain}.parquet"
        expected = next(
            f["sha256"] for f in manifest["files"] if f["path"] == f"examples/{domain}.parquet"
        )
        if sha256_file(gold_path) != expected:
            raise ValueError("original benchmark gold drift")
        lookup = {d: i for i, d in enumerate(json.loads((path / "document_ids.json").read_text()))}
        golds = {
            r["id"]: {lookup[d] for d in r["gold_ids"]}
            for r in pq.read_table(gold_path).to_pylist()
        }
        rows = [json.loads(s) for s in (path / "rankings.jsonl").read_text().splitlines()]
        if len(rows) != check["queries"]:
            raise ValueError("verified query coverage drift")
        methods = {}
        for method in ("tuned_fusion", "router"):
            measured = []
            for row in rows:
                q, rankings = row["query_id"], row["rankings"]
                detail = diagnose(rankings["tuned_hybrid"], rankings[method], golds[q])
                measured.append({"query_id": q, **detail})
            methods[method] = describe(measured)
        results[domain] = methods
        input_hashes[f"{domain}/summary.json"] = check["summary_sha256"]
        input_hashes[f"examples/{domain}.parquet"] = expected
    if not results:
        raise ValueError("no completed verified domains")
    result = {
        "scope": "post-hoc descriptive; no new model selection or subgroup significance",
        "external_terminal_state": checked["terminal"]["state"],
        "pooled_success_claimed": False,
        "analysis_runner_sha256": sha256_file(Path(__file__)),
        "protocol_sha256": sha256_file(Path("docs/nc14_external_error_protocol.md")),
        "inputs_sha256": input_hashes,
        "domains": results,
        "warning": "Incomplete qrels: unjudged is not known irrelevant; ceilings are offline only.",
    }
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"domains_analyzed": list(results)}))


if __name__ == "__main__":
    main()
