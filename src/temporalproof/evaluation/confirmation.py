"""Frozen train500 fit with prospective remaining-training-group evaluation."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, normalize, verify_split
from temporalproof.evaluation.baseline import _write_json, evaluate_query, source_snapshot
from temporalproof.evaluation.candidate_depth import SEED, SOURCE_SHA, cache_index
from temporalproof.evaluation.exact_start import query_day
from temporalproof.evaluation.pair_audit import stratified_candidates
from temporalproof.evaluation.pair_logistic import grams, pair_features, temporal_pair_features
from temporalproof.evaluation.pilot import PilotConfig, write_rows
from temporalproof.evaluation.qet_ablation import ALL_METRICS, canonical_train_ids
from temporalproof.evaluation.rank_blend import load_trec, verify_source
from temporalproof.retrieval.bm25 import BM25Retriever, Hit
from temporalproof.retrieval.document_time import analyze_document_time
from temporalproof.retrieval.encoder import DEFAULT_MODEL, E5Encoder
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.query_time import analyze_query_time
from temporalproof.routing.cross_validation import grouped_interval


def confirmation_ids(train_groups, fit_ids, inspected_ids):
    excluded = set(fit_ids) | set(inspected_ids)
    selected = [q for group in train_groups if not excluded.intersection(group) for q in group]
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    root = Path("artifacts/m4/company_policies_train500_v1")
    source = verify_source(root, SOURCE_SHA)
    if source["archive_sha256"] != ARCHIVE_SHA256 or source["split_sha256"] != sha256_file(
        DEFAULT_SPLIT
    ):
        raise ValueError("data mismatch")
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    verify_split(split, records, ARCHIVE_SHA256)
    fit_ids = canonical_train_ids(
        split,
        SimpleNamespace(seed=SEED, query_count=500),
        json.loads((root / "plan.json").read_text()),
    )
    audit_root = Path("artifacts/m4/query_time_roles_train_v2")
    verify_source(audit_root, "823be6ec0589e7b1797e5bb16da457bc7e147f58f237987bddcd132ccf0c3598")
    inspected = json.loads((audit_root / "plan.json").read_text())["inspection_sample_ids"]
    inspected = sorted(set(inspected) | {r.index for r in records[:50]})
    held_ids = confirmation_ids(split.groups["train"], fit_ids, inspected)
    if set(held_ids) & (set(fit_ids) | set(inspected)):
        raise ValueError("query overlap")
    audit_path = Path("experiments/results/m4_document_time_audit_train_v1.json")
    if (
        sha256_file(audit_path)
        != "7459449e924a2f7c1ef16a703d8bd320f07cd5a41f3dfd6478db40930e51e271"
    ):
        raise ValueError("document audit changed")
    frozen = json.loads(
        Path("experiments/results/m4_document_time_audit_train_v1.json").read_text()
    )["frozen_extractor"]
    retrieval = Path(__file__).parents[1] / "retrieval"
    if (
        sha256_file(retrieval / "query_time.py") != frozen["date_parser_sha256"]
        or sha256_file(retrieval / "document_time.py") != frozen["module_sha256"]
    ):
        raise ValueError("parser changed")
    args.output.mkdir(parents=True)
    protocol = {
        "stage": "M4.20",
        "fit_query_ids": fit_ids,
        "confirmation_query_ids": held_ids,
        "excluded_inspected_ids": inspected,
        "fit_count": len(fit_ids),
        "confirmation_count": len(held_ids),
        "partition": "remaining_train_groups",
        "source_manifest_sha256": SOURCE_SHA,
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": sha256_file(DEFAULT_SPLIT),
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "document_scope": "full shared unlabeled corpus",
        "models": ["non_temporal", "temporal"],
        "baseline": "original hybrid top100",
        "primary": "frozen temporal model versus hybrid full-qrel nDCG10",
        "model": "StandardScaler balanced LogisticRegression C1 max_iter2000",
        "sampler": "one weak pair per rank quartile excluding own positive text aliases",
        "seed": SEED,
        "bootstrap_samples": 2000,
        "exclusions": "all train500 groups, M4.4 inspection groups and M0 first50 record groups",
        "validation_evaluated": False,
        "test_evaluated": False,
    }
    _write_json(args.output / "plan.json", protocol)
    if args.select_only:
        print(json.dumps({"fit": len(fit_ids), "confirmation": len(held_ids)}))
        return
    by_query = {r.index: r for r in records}
    documents = [d for r in records for d in r.docs_ko]
    texts = {d.global_doc_id: d.text for d in documents}
    words = {d: set(normalize(text).split()) for d, text in texts.items()}
    trigrams = {d: grams(text) for d, text in texts.items()}
    dates = {d: analyze_document_time(text).start for d, text in texts.items()}

    def features(q, hits):
        query = by_query[q].query_ko
        qw, qg = set(normalize(query).split()), grams(query)
        target = query_day(analyze_query_time(query))
        return np.array(
            [
                pair_features(qw, qg, words[h.doc_id], trigrams[h.doc_id], rank, h.score)
                + temporal_pair_features(target, dates[h.doc_id])
                for rank, h in enumerate(hits, 1)
            ]
        )

    fast = load_trec(root / "fast/run.trec", fit_ids, 100)
    x, y = [], []
    for q in fit_ids:
        positive = set(by_query[q].gold_docs_final_global)
        if not positive.intersection(h.doc_id for h in fast[q]):
            continue
        weak = set(stratified_candidates([h.doc_id for h in fast[q]], positive, texts))
        matrix = features(q, fast[q])
        for i, h in enumerate(fast[q]):
            if h.doc_id in positive or h.doc_id in weak:
                x.append(matrix[i])
                y.append(int(h.doc_id in positive))
    x = np.array(x)
    y = np.array(y)
    models = {}
    model_states = {}
    for name, width in (("non_temporal", 4), ("temporal", 6)):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1, class_weight="balanced", max_iter=2000, random_state=SEED),
        )
        model.fit(x[:, :width], y)
        models[name] = (model, width)
        scaler, lr = model.steps[0][1], model.steps[1][1]
        model_states[name] = {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "coef": lr.coef_.tolist(),
            "intercept": lr.intercept_.tolist(),
        }
    _write_json(args.output / "frozen_models.json", model_states)

    config = PilotConfig.model_validate_json((root / "config.json").read_text())
    encoder = E5Encoder(
        DEFAULT_MODEL, batch_size=config.encoder_batch_size, max_length=config.encoder_max_length
    )
    fast_manifest = json.loads((root / "fast/manifest.json").read_text())
    dense = cache_index(
        Path("artifacts/embeddings/e5_small"), fast_manifest["encoder_cache"], documents
    )
    sparse = BM25Retriever(
        documents, k1=config.baseline.k1, b=config.baseline.b, epsilon=config.baseline.epsilon
    )
    # Check the collection against source queries before new query outcomes.
    for q in fit_ids[:3]:
        query = by_query[q].query_ko
        semantic = dense.search(encoder.encode([query], kind="query")[0], 100)
        if (
            reciprocal_rank_fusion([sparse.search(query, 100), semantic], 100, config.rrf_offset)
            != fast[q]
        ):
            raise ValueError("GPU baseline parity failed")
    predictions = []
    for position, q in enumerate(held_ids, 1):
        query = by_query[q].query_ko
        semantic = dense.search(encoder.encode([query], kind="query")[0], 100)
        baseline = reciprocal_rank_fusion(
            [sparse.search(query, 100), semantic], 100, config.rrf_offset
        )
        matrix = features(q, baseline)
        row = {"query_id": q, "baseline_ids": [h.doc_id for h in baseline]}
        for name, (model, width) in models.items():
            scores = model.decision_function(matrix[:, :width])
            row[name + "_ids"] = [
                h.doc_id
                for h in sorted(
                    [Hit(h.doc_id, float(s)) for h, s in zip(baseline, scores, strict=True)],
                    key=lambda h: (-h.score, h.doc_id),
                )
            ]
        predictions.append(row)
        if position % 200 == 0:
            print(f"Collected {position}/{len(held_ids)}", flush=True)
    write_rows(args.output / "predictions.jsonl", predictions)
    # Confirmation labels enter evaluation after all predictions have been saved.
    rows = []
    for row in predictions:
        q = row["query_id"]
        result = {"query_id": q}
        for name in ("baseline", "non_temporal", "temporal"):
            hits = [Hit(d, 1 / rank) for rank, d in enumerate(row[name + "_ids"], 1)]
            result[name] = evaluate_query(by_query[q], hits)
        rows.append(result)
    write_rows(args.output / "per_query.jsonl", rows)
    group_map = {q: str(sorted(g)) for g in split.groups["train"] for q in g}
    result = {
        **protocol,
        "fit_pairs": len(y),
        "fit_positive_pairs": int(y.sum()),
        "metrics": {},
        "confirmation_groups": len({group_map[q] for q in held_ids}),
    }
    for name in ("non_temporal", "temporal"):
        result["metrics"][name] = {}
        for metric in ALL_METRICS:
            a = np.array([r["baseline"][metric] for r in rows])
            b = np.array([r[name][metric] for r in rows])
            if metric == "recall_at_100" and not np.array_equal(a, b):
                raise ValueError("candidate recall changed")
            result["metrics"][name][metric] = {
                "baseline": float(a.mean()),
                "model": float(b.mean()),
                "delta": float((b - a).mean()),
                "paired_group_95_interval": grouped_interval(
                    b - a, [group_map[q] for q in held_ids], SEED, 2000
                ),
            }
    delta = np.array([r["temporal"]["ndcg_at_10"] - r["non_temporal"]["ndcg_at_10"] for r in rows])
    result["temporal_vs_non_temporal"] = {
        "delta": float(delta.mean()),
        "paired_group_95_interval": grouped_interval(
            delta, [group_map[q] for q in held_ids], SEED, 2000
        ),
    }
    result["primary_positive_interval"] = (
        result["metrics"]["temporal"]["ndcg_at_10"]["paired_group_95_interval"][0] > 0
    )
    _write_json(args.output / "encoder_profile.json", encoder.profile())
    _write_json(args.output / "summary.json", result)
    print(
        json.dumps(
            {
                "confirmation": len(held_ids),
                "metrics": result["metrics"],
                "temporal_vs_non": result["temporal_vs_non_temporal"],
            }
        )
    )


if __name__ == "__main__":
    main()
