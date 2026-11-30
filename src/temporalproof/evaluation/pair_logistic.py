"""Grouped OOF lexical-pair logistic reranker feasibility experiment."""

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
from temporalproof.evaluation.candidate_depth import BOOTSTRAPS, SEED, SOURCE_SHA
from temporalproof.evaluation.document_time_audit import train_passages
from temporalproof.evaluation.exact_start import query_day
from temporalproof.evaluation.pair_audit import fold_map, stratified_candidates, weak_candidates
from temporalproof.evaluation.pilot import write_rows
from temporalproof.evaluation.qet_ablation import ALL_METRICS, canonical_train_ids
from temporalproof.evaluation.rank_blend import load_trec, verify_source
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.document_time import analyze_document_time
from temporalproof.retrieval.query_time import analyze_query_time
from temporalproof.routing.cross_validation import grouped_interval
from temporalproof.routing.targets import training_groups


def grams(text):
    value = "".join(normalize(text).split())
    return {value[i : i + 3] for i in range(max(0, len(value) - 2))}


def overlap(left, right):
    return len(left & right) / max(1, len(left | right))


def pair_features(
    query_words, query_grams, doc_words, doc_grams, rank, score, *, feature_set="all"
):
    if feature_set == "retrieval":
        return [1 / rank, score]
    text = [overlap(query_words, doc_words), overlap(query_grams, doc_grams)]
    if feature_set == "text":
        return text
    if feature_set != "all":
        raise ValueError("unknown feature set")
    return [*text, 1 / rank, score]


def temporal_pair_features(target, document_start):
    known = target is not None and document_start is not None
    return [int(known), int(known and document_start.date() == target)]


def permute_temporal_rows(dates, query_id, *, match_only=False, seed=SEED):
    """Shuffle joint temporal rows with a fixed label-independent query seed."""
    values = np.asarray(dates)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("expected two temporal columns")
    rng = np.random.default_rng(np.random.SeedSequence([seed, query_id]))
    if match_only:
        result = values.copy()
        known = np.flatnonzero(values[:, 0] == 1)
        result[known, 1] = values[known[rng.permutation(len(known))], 1]
        return result
    return values[rng.permutation(len(values))].copy()


def temporal_columns(dates, *, availability_only=False):
    values = np.asarray(dates)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("expected two temporal columns")
    return values[:, :1] if availability_only else values


def document_population(records, train_ids, scope):
    if scope == "corpus":
        return [doc for record in records for doc in record.docs_ko]
    if scope != "train":
        raise ValueError("unknown document scope")
    return train_passages(records, train_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampler", choices=("top", "stratified"), default="top")
    parser.add_argument("--feature-set", choices=("all", "text", "retrieval"), default="all")
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--document-scope", choices=("train", "corpus"), default="train")
    parser.add_argument("--coverage-only", action="store_true")
    parser.add_argument("--availability-only", action="store_true")
    parser.add_argument("--shuffle-temporal", action="store_true")
    parser.add_argument("--shuffle-match", action="store_true")
    parser.add_argument("--permutation-seed", type=int, choices=(1729, 1730, 1731), default=1729)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    if args.temporal and (args.sampler != "stratified" or args.feature_set != "all"):
        parser.error("temporal experiment requires stratified sampling and all baseline features")
    if args.shuffle_match and (not args.temporal or args.shuffle_temporal):
        parser.error("match-only shuffling requires temporal mode and excludes joint shuffling")
    if args.permutation_seed != SEED and not args.shuffle_match:
        parser.error("extra permutation seeds apply only to match-only shuffling")
    if args.shuffle_temporal and not args.temporal:
        parser.error("temporal shuffling requires --temporal")
    if args.availability_only and (
        not args.temporal or args.shuffle_temporal or args.shuffle_match
    ):
        parser.error("availability-only requires temporal mode without permutation flags")
    if (args.document_scope == "corpus" or args.coverage_only) and not args.temporal:
        parser.error("document-scope and coverage experiments require --temporal")
    root = Path("artifacts/m4/company_policies_train500_v1")
    manifest = verify_source(root, SOURCE_SHA)
    if manifest["archive_sha256"] != ARCHIVE_SHA256 or manifest["split_sha256"] != sha256_file(
        DEFAULT_SPLIT
    ):
        raise ValueError("data mismatch")
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    verify_split(split, records, ARCHIVE_SHA256)
    ids = canonical_train_ids(
        split,
        SimpleNamespace(seed=SEED, query_count=500),
        json.loads((root / "plan.json").read_text()),
    )
    fast = load_trec(root / "fast/run.trec", ids, 100)
    by_query = {r.index: r for r in records}
    texts = {d.global_doc_id: d.text for r in records for d in r.docs_ko}
    groups = training_groups(split)
    folds = fold_map(ids, groups)
    args.output.mkdir(parents=True)
    feature_names = {
        "text": ["word_jaccard", "character_trigram_jaccard"],
        "retrieval": ["inverse_fast_rank", "fast_rrf_score"],
        "all": ["word_jaccard", "character_trigram_jaccard", "inverse_fast_rank", "fast_rrf_score"],
    }
    temporal_dates = {}
    temporal_provenance = {}
    if args.temporal:
        audit = Path("experiments/results/m4_document_time_audit_train_v1.json")
        if sha256_file(audit) != "7459449e924a2f7c1ef16a703d8bd320f07cd5a41f3dfd6478db40930e51e271":
            raise ValueError("document audit differs")
        frozen = json.loads(audit.read_text())["frozen_extractor"]
        retrieval = Path(__file__).parents[1] / "retrieval"
        if (
            sha256_file(retrieval / "query_time.py") != frozen["date_parser_sha256"]
            or sha256_file(retrieval / "document_time.py") != frozen["module_sha256"]
        ):
            raise ValueError("frozen date parser differs")
        population = document_population(
            records, set(split.query_ids("train")), args.document_scope
        )
        temporal_dates = {
            doc.global_doc_id: analyze_document_time(doc.text).start for doc in population
        }
        temporal_provenance = {
            "parser_pins": frozen,
            "document_scope": (
                "full shared corpus including duplicate IDs"
                if args.document_scope == "corpus"
                else "M4.6 train-only normalized-text representatives"
            ),
            "documents_processed": len(population),
            "documents_with_start": sum(value is not None for value in temporal_dates.values()),
            "features": (
                ["both_policy_days_available"]
                if args.availability_only
                else ["both_policy_days_available", "exact_policy_start_day_match"]
            ),
            "query_scope": "unique explicit policy-day target only",
        }
    protocol = {
        "stage": "M4.19"
        if args.document_scope == "corpus"
        else "M4.18"
        if args.availability_only
        else "M4.17"
        if args.shuffle_match
        else "M4.16"
        if args.shuffle_temporal
        else "M4.15"
        if args.temporal
        else "M4.14"
        if args.feature_set != "all"
        else ("M4.13" if args.sampler == "stratified" else "M4.12"),
        "feature_set": args.feature_set,
        "sampler": args.sampler,
        "partition": "train",
        "query_count": 500,
        "seed": SEED,
        "folds": 5,
        "model": "StandardScaler plus balanced LogisticRegression C1 max_iter2000",
        "features": feature_names[args.feature_set] + temporal_provenance.get("features", []),
        "temporal": temporal_provenance,
        "match_only_permutation_seed": args.permutation_seed if args.shuffle_match else None,
        "temporal_permutation": (
            "match column within known-date rows, availability fixed"
            if args.shuffle_match
            else "joint within-query rows using SeedSequence([1729,query_id])"
            if args.shuffle_temporal
            else None
        ),
        "fit_positives": "published positives inside each fit query top100",
        "fit_weak_examples": (
            "one hash-selected unique unjudged text per rank band 1-25/26-50/51-75/76-100"
            if args.sampler == "stratified"
            else "first four unique unjudged texts excluding own positive text aliases"
        ),
        "queries_without_pool_positive": "excluded from fit, retained in held-out evaluation",
        "primary": "grouped_OOF_ndcg10",
        "gate": "positive_paired_group_interval_lower_bound",
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "source_manifest_sha256": SOURCE_SHA,
        "split_sha256": sha256_file(DEFAULT_SPLIT),
        "validation_evaluated": False,
        "test_evaluated": False,
    }
    _write_json(args.output / "plan.json", protocol)
    doc_ids = {h.doc_id for hits in fast.values() for h in hits}
    word_sets = {d: set(normalize(texts[d]).split()) for d in doc_ids}
    gram_sets = {d: grams(texts[d]) for d in doc_ids}
    vectors, labels, training_indices = {}, {}, {}
    temporal_coverage = {
        "comparable_pair_occurrences": 0,
        "matched_pair_occurrences": 0,
        "queries_with_comparable_pairs": 0,
    }
    for q in ids:
        query = by_query[q].query_ko
        qw, qg = set(normalize(query).split()), grams(query)
        vectors[q] = np.array(
            [
                pair_features(
                    qw,
                    qg,
                    word_sets[h.doc_id],
                    gram_sets[h.doc_id],
                    rank,
                    h.score,
                    feature_set=args.feature_set,
                )
                for rank, h in enumerate(fast[q], 1)
            ]
        )
        if args.temporal:
            target = query_day(analyze_query_time(query))
            dates = np.array(
                [temporal_pair_features(target, temporal_dates.get(h.doc_id)) for h in fast[q]]
            )
            if args.shuffle_temporal or args.shuffle_match:
                dates = permute_temporal_rows(
                    dates, q, match_only=args.shuffle_match, seed=args.permutation_seed
                )
            temporal_coverage["comparable_pair_occurrences"] += int(dates[:, 0].sum())
            temporal_coverage["matched_pair_occurrences"] += int(dates[:, 1].sum())
            temporal_coverage["queries_with_comparable_pairs"] += int(dates[:, 0].any())
            vectors[q] = np.column_stack(
                (vectors[q], temporal_columns(dates, availability_only=args.availability_only))
            )
        if args.coverage_only:
            continue
        positive = set(by_query[q].gold_docs_final_global)
        labels[q] = np.array([int(h.doc_id in positive) for h in fast[q]])
        sampler = stratified_candidates if args.sampler == "stratified" else weak_candidates
        chosen = set(sampler([h.doc_id for h in fast[q]], positive, texts))
        training_indices[q] = [
            i for i, h in enumerate(fast[q]) if h.doc_id in positive or h.doc_id in chosen
        ]
    _write_json(args.output / "coverage.json", temporal_coverage)
    if args.coverage_only:
        print(json.dumps(temporal_coverage, sort_keys=True))
        return
    models, predictions = [], {}
    for fold in range(5):
        train = [q for q in ids if folds[q] != fold and labels[q].sum() > 0]
        held = [q for q in ids if folds[q] == fold]
        if {groups[q] for q in train} & {groups[q] for q in held}:
            raise ValueError("fold group overlap")
        x = np.concatenate([vectors[q][training_indices[q]] for q in train])
        y = np.concatenate([labels[q][training_indices[q]] for q in train])
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1, class_weight="balanced", max_iter=2000, random_state=SEED),
        )
        model.fit(x, y)
        scaler, lr = model.steps[0][1], model.steps[1][1]
        models.append(
            {
                "fold": fold,
                "fit_queries": train,
                "held_queries": held,
                "fit_pairs": len(y),
                "fit_positives": int(y.sum()),
                "positive_feature_means": x[y == 1].mean(axis=0).tolist(),
                "weak_feature_means": x[y == 0].mean(axis=0).tolist(),
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "coef": lr.coef_.tolist(),
                "intercept": lr.intercept_.tolist(),
            }
        )
        for q in held:
            scores = model.decision_function(vectors[q])
            predictions[q] = sorted(
                [Hit(h.doc_id, float(s)) for h, s in zip(fast[q], scores, strict=True)],
                key=lambda h: (-h.score, h.doc_id),
            )
    rows = []
    for q in ids:
        before = evaluate_query(by_query[q], fast[q])
        after = evaluate_query(by_query[q], predictions[q])
        if before["recall_at_100"] != after["recall_at_100"]:
            raise ValueError("candidate recall changed")
        rows.append({"query_id": q, "fold": folds[q], "baseline": before, "learned": after})
    write_rows(args.output / "per_query.jsonl", rows)
    _write_json(args.output / "models.json", models)
    result = {**protocol, "metrics": {}, "fit_pair_counts": [m["fit_pairs"] for m in models]}
    for metric in ALL_METRICS:
        a = np.array([r["baseline"][metric] for r in rows])
        b = np.array([r["learned"][metric] for r in rows])
        result["metrics"][metric] = {
            "baseline": float(a.mean()),
            "learned": float(b.mean()),
            "delta": float((b - a).mean()),
            "paired_group_95_interval": grouped_interval(
                b - a, [groups[q] for q in ids], SEED, BOOTSTRAPS
            ),
        }
    if args.temporal:
        result["temporal_coverage"] = temporal_coverage
    result["train_gate_passed"] = result["metrics"]["ndcg_at_10"]["paired_group_95_interval"][0] > 0
    _write_json(args.output / "summary.json", result)
    print(json.dumps(result["metrics"], sort_keys=True))


if __name__ == "__main__":
    main()
