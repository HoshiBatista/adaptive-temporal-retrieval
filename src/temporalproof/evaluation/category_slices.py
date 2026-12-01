"""CAT: paired per-category slices of any two arms in a per-query JSONL file.

Category strings in TimelyRAG include spelling and language variants; they are mapped to six
canonical question types by fixed keyword rules (anything else is `other`). Intervals are
paired group bootstraps: Company uses the frozen split groups, transfer domains use the same
`build_groups` policy as T1. Slices are descriptive: no correction across categories.
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from temporalproof.data.domains import DOMAINS, load_domain_records
from temporalproof.data.source import DEFAULT_ARCHIVE, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, build_groups
from temporalproof.routing.cross_validation import grouped_interval

CANONICAL = (
    "implicit_time",
    "exemptions",
    "multiple_versions",
    "emergency_temporary",
    "historical",
    "content_changes",
)
RULES = (
    ("implicit_time", ("implicit", "암시")),
    ("exemptions", ("exemption",)),
    ("multiple_versions", ("multiple version", "여러 버전")),
    ("emergency_temporary", ("emergency", "temporary", "비상", "임시")),
    ("historical", ("histor", "歴史")),
    ("content_changes", ("change", "변경")),
)


def canonical_category(raw: str) -> str:
    text = raw.casefold()
    for name, keys in RULES:
        if any(key in text for key in keys):
            return name
    return "other"


def arm_value(row: dict, arm: str, metric: str) -> float:
    return float(row[arm][metric])


def slices(rows, categories, groups, candidate, control, metric, seed=1729, samples=2000):
    by_category = defaultdict(list)
    for row in rows:
        by_category[categories[row["query_id"]]].append(row)
    by_category["all"] = list(rows)
    output = {}
    for name in [*CANONICAL, "other", "all"]:
        items = by_category.get(name, [])
        if not items:
            continue
        a = np.array([arm_value(r, control, metric) for r in items])
        b = np.array([arm_value(r, candidate, metric) for r in items])
        labels = [groups[r["query_id"]] for r in items]
        output[name] = {
            "queries": len(items),
            "groups": len(set(labels)),
            "control": float(a.mean()),
            "candidate": float(b.mean()),
            "delta": float((b - a).mean()),
            "relative_delta": float((b - a).mean() / a.mean()) if a.mean() > 0 else None,
            "interval_95": (
                grouped_interval(b - a, labels, seed, samples) if len(set(labels)) > 1 else None
            ),
            "gains_regressions": [int((b - a > 1e-12).sum()), int((b - a < -1e-12).sum())],
        }
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=sorted(DOMAINS), required=True)
    parser.add_argument("--per-query", type=Path, required=True)
    parser.add_argument("--candidate", required=True, help="arm key in the per-query rows")
    parser.add_argument("--control", required=True)
    parser.add_argument("--metric", default="ndcg_at_10")
    parser.add_argument("--output", type=Path, required=True, help="new JSON path")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    args = parser.parse_args(argv)
    records = load_domain_records(args.archive, args.domain)
    categories = {r.index: canonical_category(r.category) for r in records}
    rows = [json.loads(line) for line in args.per_query.read_text().splitlines() if line]
    ids = {int(r["query_id"]) for r in rows}
    if args.domain == "company_policies":
        split = SplitManifest.model_validate_json(args.split.read_text())
        groups = {q: f"{part}:{min(g)}" for part, gs in split.groups.items() for g in gs for q in g}
    else:
        built, _ = build_groups(records)
        groups = {q: f"{args.domain}:{min(g)}" for g in built for q in g}
    if not ids <= groups.keys():
        raise ValueError("per-query rows contain unknown query IDs")
    raw_counts = defaultdict(int)
    for record in records:
        if record.index in ids:
            raw_counts[record.category] += 1
    result = {
        "stage": "CAT",
        "domain": args.domain,
        "per_query_file_sha256": sha256_file(args.per_query),
        "candidate": args.candidate,
        "control": args.control,
        "metric": args.metric,
        "category_mapping": {raw: canonical_category(raw) for raw in sorted(raw_counts)},
        "slices": slices(rows, categories, groups, args.candidate, args.control, args.metric),
        "note": "descriptive per-category slices; no multiplicity correction",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    for name, s in result["slices"].items():
        print(
            f"{name:20s} n={s['queries']:4d} {s['control']:.4f} -> {s['candidate']:.4f} "
            f"Δ {s['delta']:+.4f} {s['interval_95']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
