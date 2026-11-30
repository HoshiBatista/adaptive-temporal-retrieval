"""V3-D: version-family structure and within-family headroom on train fit queries.

Candidates are the Kiwi BM25 top-K of fit queries (train minus internal dev), so no
fine-tuned encoder score biases the diagnostic. For each similarity threshold the run
reports family structure, an oracle within-family upper bound and a label-free as-of rule.
Record membership is used only to describe family purity. No validation or test data.
"""

import argparse
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, verify_split
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.error_decomposition import char_trigrams
from temporalproof.evaluation.metrics import ndcg_at_k
from temporalproof.retrieval.document_time import analyze_document_time
from temporalproof.retrieval.korean_bm25 import KiwiTokenizer, TokenizedBM25
from temporalproof.retrieval.query_time import analyze_query_time
from temporalproof.retrieval.version_families import (
    as_of_key,
    families_from_pairs,
    oracle_key,
    pair_similarities,
    reorder_within_families,
)
from temporalproof.routing.cross_validation import grouped_interval
from temporalproof.training.contrastive import internal_dev_groups

STAGE = "V3-D"
TAUS = (0.3, 0.4, 0.5, 0.6, 0.7)
DEPTH = 100
SEED, SAMPLES = 1729, 2000


def strict_anchor(query: str) -> datetime | None:
    """M4.4 conservative policy/as-of target (day precision) or None."""
    return analyze_query_time(query).selected_time


def any_date_anchor(query: str) -> datetime | None:
    """Latest explicit calendar lower bound mentioned in the query, any role."""
    mentions = [
        m.lower
        for m in analyze_query_time(query).mentions
        if m.status == "explicit" and m.lower is not None
    ]
    return max(mentions) if mentions else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output", type=Path, required=True, help="new JSON path")
    parser.add_argument("--query-limit", type=int, help="optional smoke limit")
    args = parser.parse_args(argv)
    split = SplitManifest.model_validate_json(args.split.read_text())
    records = load_archive_records(args.archive)
    verify_split(split, records, ARCHIVE_SHA256)
    by_id = {r.index: r for r in records}
    dev = internal_dev_groups(split.groups["train"], SEED, 10)
    fit_ids = [q for q in split.query_ids("train") if q not in dev]
    if args.query_limit:
        fit_ids = fit_ids[: args.query_limit]
    groups = {q: f"train:{min(g)}" for g in split.groups["train"] for q in g}
    owner = {d.global_doc_id: r.index for r in records for d in r.docs_ko}
    documents = sorted((d for r in records for d in r.docs_ko), key=lambda d: d.global_doc_id)
    texts = {d.global_doc_id: d.text for d in documents}
    doc_ids = np.array([d.global_doc_id for d in documents], dtype=np.int64)
    kiwi = TokenizedBM25(documents, KiwiTokenizer())
    grams: dict[int, frozenset[str]] = {}
    starts: dict[int, datetime | None] = {}

    rows = []
    for q in fit_ids:
        record = by_id[q]
        relevant = set(record.gold_docs_final_global)
        scores = kiwi.scores(record.query_ko)
        ranking = [int(doc_ids[i]) for i in np.lexsort((doc_ids, -scores))[:DEPTH]]
        for d in ranking:
            if d not in grams:
                grams[d] = char_trigrams(texts[d])
                starts[d] = analyze_document_time(texts[d]).start
        rank = {d: i for i, d in enumerate(ranking)}
        pairs = pair_similarities([grams[d] for d in ranking])
        anchors = {
            "strict": strict_anchor(record.query_ko),
            "any": any_date_anchor(record.query_ko),
        }
        row = {
            "query_id": q,
            "fast": ndcg_at_k(ranking, relevant, 10),
            "positive_in_pool": bool(relevant & set(ranking)),
            "anchor_known": {k: v is not None for k, v in anchors.items()},
            "taus": {},
        }
        for tau in TAUS:
            labels = families_from_pairs(len(ranking), pairs, tau)
            top_labels = labels[:10]
            multi = {lab for lab in top_labels if top_labels.count(lab) > 1}
            same_family = [(i, j) for i, j, s in pairs if s >= tau]
            purity = (
                float(np.mean([owner[ranking[i]] == owner[ranking[j]] for i, j in same_family]))
                if same_family
                else None
            )
            entry = {
                "oracle": ndcg_at_k(
                    reorder_within_families(ranking, labels, oracle_key(relevant, rank)),
                    relevant,
                    10,
                ),
                "top10_in_multi_member_family": sum(lab in multi for lab in top_labels),
                "edge_record_purity": purity,
            }
            for name, anchor in anchors.items():
                key = as_of_key(anchor, starts, rank)
                entry[f"as_of_{name}"] = ndcg_at_k(
                    reorder_within_families(ranking, labels, key), relevant, 10
                )
            row["taus"][str(tau)] = entry
        rows.append(row)

    labels = [groups[r["query_id"]] for r in rows]
    fast = np.array([r["fast"] for r in rows])

    def paired(values: np.ndarray) -> dict:
        delta = values - fast
        return {
            "mean": float(values.mean()),
            "delta_vs_fast": float(delta.mean()),
            "interval_95": grouped_interval(delta, labels, SEED, SAMPLES),
            "gains_regressions": [int((delta > 1e-12).sum()), int((delta < -1e-12).sum())],
        }

    by_tau = {}
    for tau in TAUS:
        t = str(tau)
        purities = [r["taus"][t]["edge_record_purity"] for r in rows]
        by_tau[t] = {
            "oracle_within_family": paired(np.array([r["taus"][t]["oracle"] for r in rows])),
            "as_of_strict_anchor": paired(np.array([r["taus"][t]["as_of_strict"] for r in rows])),
            "as_of_any_date_anchor": paired(np.array([r["taus"][t]["as_of_any"] for r in rows])),
            "mean_top10_in_multi_member_family": float(
                np.mean([r["taus"][t]["top10_in_multi_member_family"] for r in rows])
            ),
            "mean_edge_record_purity": float(np.mean([p for p in purities if p is not None])),
        }
    summary = {
        "stage": STAGE,
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": sha256_file(args.split),
        "partition": "train fit (train minus internal dev)",
        "candidates": f"Kiwi BM25 top{DEPTH}",
        "query_count": len(rows),
        "group_count": len(set(labels)),
        "fast_ndcg_at_10": float(fast.mean()),
        "queries_with_positive_in_pool": int(sum(r["positive_in_pool"] for r in rows)),
        "anchor_coverage": {
            k: int(sum(r["anchor_known"][k] for r in rows)) for k in ("strict", "any")
        },
        "document_start_coverage_in_pools": float(
            np.mean([v is not None for v in starts.values()])
        ),
        "by_tau": by_tau,
        "validation_or_test_used": False,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(
        json.dumps(
            {
                t: {k: v["mean"] if isinstance(v, dict) else v for k, v in d.items()}
                for t, d in by_tau.items()
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
