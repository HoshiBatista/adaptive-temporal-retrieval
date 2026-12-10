"""Deterministic train-only TimeQA schema/span/date-pair audit, no model inference."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.budget_policy import write_new

EXPECTED = "99eec0514569ecbdea087ae3751a1e7d5ae0e45fcf82f9b4e9226f30967939b5"
YEAR = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2})\b")


def summarize(rows, sample_size=40):
    if len({r["index"] for r in rows}) != len(rows):
        raise ValueError("duplicate article ID")
    sample = sorted(rows, key=lambda r: hashlib.sha256(r["index"].encode()).digest())[:sample_size]
    stats = Counter()
    schemas = Counter()
    selected = []
    for row in sample:
        schemas[tuple(sorted(row))] += 1
        groups = defaultdict(list)
        selected.append(hashlib.sha256(row["index"].encode()).hexdigest())
        for query, annotations in row["questions"]:
            stats["queries"] += 1
            years = YEAR.findall(query)
            if len(years) == 1:
                groups[YEAR.sub("YEAR", query).casefold()].append(
                    (years[0], {a["para"] for a in annotations})
                )
            for a in annotations:
                stats["annotations"] += 1
                if not 0 <= a["para"] < len(row["paras"]):
                    raise ValueError("answer paragraph out of bounds")
                paragraph = row["paras"][a["para"]]
                stats["span_exact_exclusive"] += paragraph[a["from"] : a["end"]] == a["answer"]
                stats["answer_substring"] += a["answer"] in paragraph
        for group in groups.values():
            for i, a in enumerate(group):
                for b in group[i + 1 :]:
                    if a[0] != b[0]:
                        stats["distinct_year_pairs"] += 1
                        stats["different_gold_para_pairs"] += a[1] != b[1]
                        stats["disjoint_gold_para_pairs"] += not a[1] & b[1]
    return {
        "articles": len(rows),
        "sample_articles": len(sample),
        "counts": dict(stats),
        "article_field_schemas": [{"fields": list(k), "count": v} for k, v in schemas.items()],
        "selected_article_id_sha256": selected,
        "span_fields": "from/end are character offsets, not validity dates",
        "time_pair_rule": "exact casefold query template after replacing one four-digit year",
        "native_document_valid_intervals_observed": False,
        "passage_qrel_scope": "published answer paragraph anchors; completeness unverified",
        "role": "human-annotated train audit/development only",
        "new_model_inference": False,
        "new_final_rows_read": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("artifacts/research_nc9_20261210/timeqa_human_annotated_train.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256_file(args.input) != EXPECTED:
        raise ValueError("pinned train file changed")
    result = summarize(json.loads(args.input.read_text()))
    result.update(
        stage="NC9_TIMEQA_TRAIN_AUDIT",
        source_sha256=EXPECTED,
        source_revision="38b05989070c1168b2bef3d5a2656afeeba763dc",
        protocol_sha256=sha256_file(Path("docs/nc9_temporal_audit_protocol.md")),
    )
    write_new(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "selected_article_id_sha256"}))


if __name__ == "__main__":
    main()
