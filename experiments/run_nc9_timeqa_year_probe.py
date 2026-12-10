"""Frozen within-article year ablation on published TimeQA train answer anchors."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from audit_nc9_timeqa import EXPECTED, YEAR
from nc9_analysis import contrast

from temporalproof.data.source import sha256_file
from temporalproof.data.timelyqa import Document
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.retrieval.bm25 import BM25Retriever


def tokenize(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def main():
    source = Path("artifacts/research_nc9_20261210/timeqa_human_annotated_train.json")
    if sha256_file(source) != EXPECTED:
        raise ValueError("TimeQA train source changed")
    root = Path("artifacts/research_nc9_20261210/timeqa_year_probe")
    root.mkdir(exist_ok=False)
    articles = sorted(
        json.loads(source.read_text()), key=lambda r: hashlib.sha256(r["index"].encode()).digest()
    )[:40]
    predictions, golds, groups, pairs = [], {}, {}, []
    with_year = 0
    for article in articles:
        retriever = BM25Retriever(
            [
                Document(global_doc_id=i, text=tokenize(p) or " ")
                for i, p in enumerate(article["paras"])
            ]
        )
        templates = defaultdict(list)
        for i, (query, annotations) in enumerate(article["questions"]):
            key = hashlib.sha256(f"{article['index']}:{i}".encode()).hexdigest()
            golds[key] = {a["para"] for a in annotations}
            groups[key] = hashlib.sha256(article["index"].encode()).hexdigest()
            with_year += bool(YEAR.search(query))
            years = YEAR.findall(query)
            if len(years) == 1:
                templates[YEAR.sub("YEAR", query).casefold()].append((years[0], key))
            predictions.append(
                {
                    "query": key,
                    "original": [
                        h.doc_id for h in retriever.search(tokenize(query), len(article["paras"]))
                    ],
                    "year_removed": [
                        h.doc_id
                        for h in retriever.search(
                            tokenize(YEAR.sub(" ", query)), len(article["paras"])
                        )
                    ],
                }
            )
        for members in templates.values():
            for i, a in enumerate(members):
                for b in members[i + 1 :]:
                    if a[0] != b[0]:
                        pairs.append((a[1], b[1]))
    write_rows(root / "rankings.jsonl", predictions)
    outcomes = []
    for row in read_rows(root / "rankings.jsonl"):
        q = row["query"]
        outcomes.append(
            {
                "query": q,
                "group": groups[q],
                "quality": {
                    arm: {
                        "ndcg_at_10": ndcg_at_k(row[arm], golds[q], 10),
                        "recall_at_10": recall_at_k(row[arm], golds[q], 10),
                    }
                    for arm in ("original", "year_removed")
                },
            }
        )
    write_rows(root / "outcomes.jsonl", outcomes)
    write_new(
        Path("experiments/results/nc9_timeqa_year_probe_v1.json"),
        {
            "stage": "NC9_TIMEQA_WITHIN_ARTICLE_YEAR_ABLATION",
            "role": "previously audited train only",
            "source_sha256": EXPECTED,
            "protocol_sha256": sha256_file(Path("docs/nc9_timeqa_year_probe_protocol.md")),
            "queries": len(outcomes),
            "articles": len(articles),
            "queries_with_year": with_year,
            "means": {
                arm: {
                    m: sum(r["quality"][arm][m] for r in outcomes) / len(outcomes)
                    for m in ("ndcg_at_10", "recall_at_10")
                }
                for arm in ("original", "year_removed")
            },
            "primary": contrast(
                [r["quality"]["original"]["ndcg_at_10"] for r in outcomes],
                [r["quality"]["year_removed"]["ndcg_at_10"] for r in outcomes],
                [r["group"] for r in outcomes],
                1,
            ),
            "rankings_sha256": sha256_file(root / "rankings.jsonl"),
            "outcomes_sha256": sha256_file(root / "outcomes.jsonl"),
            "strict_date_pair_cases": [
                {
                    "query_hashes": [a, b],
                    "disjoint_anchors": not golds[a] & golds[b],
                    "both_original_top1_correct": all(
                        bool(r["original"]) and r["original"][0] in golds[r["query"]]
                        for r in predictions
                        if r["query"] in (a, b)
                    ),
                }
                for a, b in pairs
            ],
            "scope": "answer paragraph anchors within provided articles; incomplete judgments",
            "native_valid_time_established": False,
            "official_TimeQA_reproduction": False,
        },
    )


if __name__ == "__main__":
    main()
