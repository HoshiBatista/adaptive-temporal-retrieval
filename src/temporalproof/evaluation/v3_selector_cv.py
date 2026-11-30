"""V3-S: train the version selector on fit-query record pools; grouped 5-fold CV on fit only.

Training rows come from multi-member families inside each fit query's record pool
(`docs_ko`, published train labels). Held-out folds are scored twice: on their record
pools (R1-comparable version selection) and on their Kiwi BM25 top100 (deployable
setting, within-family reordering only). tau is chosen by the pre-declared rule: highest
mean CV nDCG@10 on Kiwi top100. The final model is fitted on all fit queries at that tau and
exported as JSON. Validation, internal dev and test are not used.
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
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
from temporalproof.retrieval.korean_bm25 import KiwiTokenizer, TokenizedBM25
from temporalproof.retrieval.version_families import (
    families_from_pairs,
    oracle_key,
    pair_similarities,
    reorder_within_families,
)
from temporalproof.retrieval.version_selector import (
    FEATURE_NAMES,
    family_features,
    feature_matrix,
    text_info,
)
from temporalproof.routing.cross_validation import grouped_interval
from temporalproof.training.contrastive import internal_dev_groups

STAGE = "V3-S"
TAUS = (0.4, 0.5, 0.6)
FOLDS, SEED, SAMPLES, DEPTH, C = 5, 1729, 2000, 100, 1.0


def fold_of(group: str) -> int:
    digest = hashlib.sha256(f"{SEED}:v3-fold:{group}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % FOLDS


def family_rows(query, ids, infos, lexical, labels):
    """Feature rows, member IDs and family indices for multi-member families only."""
    rows, members, family_ids = [], [], []
    by_family: dict[int, list[int]] = {}
    for position, label in enumerate(labels):
        by_family.setdefault(label, []).append(position)
    for positions in by_family.values():
        if len(positions) < 2:
            continue
        fam = [ids[p] for p in positions]
        feats = family_features(
            query, [infos[d] for d in fam], [lexical[d] for d in fam], positions
        )
        rows.extend(feats)
        members.extend(fam)
        family_ids.extend([positions[0]] * len(fam))
    return rows, members, family_ids


def training_set(train_rows, queries, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise rows, or symmetric within-family (positive - negative) differences."""
    if mode == "pointwise":
        x = feature_matrix([r for q in queries for r in train_rows[q][0]])
        return x, np.array([v for q in queries for v in train_rows[q][1]])
    diffs, targets = [], []
    for q in queries:
        rows, ys, fams = train_rows[q]
        matrix = feature_matrix(rows)
        for fam in set(fams):
            idx = [i for i, f in enumerate(fams) if f == fam]
            for p in (i for i in idx if ys[i]):
                for n in (i for i in idx if not ys[i]):
                    diffs.extend([matrix[p] - matrix[n], matrix[n] - matrix[p]])
                    targets.extend([1, 0])
    return np.array(diffs), np.array(targets)


def fit(x: np.ndarray, y: np.ndarray, mode: str):
    """Pairwise: no centering, no intercept, so member scores are w·(f/scale)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pairwise = mode == "pairwise"
    model = make_pipeline(
        StandardScaler(with_mean=not pairwise),
        LogisticRegression(C=C, max_iter=5000, fit_intercept=not pairwise),
    )
    return model.fit(x, y)


def reorder(ranking, labels, scored: dict[int, float]):
    rank = {d: i for i, d in enumerate(ranking)}
    return reorder_within_families(ranking, labels, lambda d: (-scored.get(d, -np.inf), rank[d]))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory")
    parser.add_argument("--query-limit", type=int, help="optional smoke limit")
    parser.add_argument("--mode", choices=("pairwise", "pointwise"), default="pairwise")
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
    folds = {q: fold_of(groups[q]) for q in fit_ids}

    tokenizer = KiwiTokenizer()
    documents = sorted((d for r in records for d in r.docs_ko), key=lambda d: d.global_doc_id)
    doc_ids = np.array([d.global_doc_id for d in documents], dtype=np.int64)
    position = {int(d): i for i, d in enumerate(doc_ids)}
    texts = {d.global_doc_id: d.text for d in documents}
    kiwi = TokenizedBM25(documents, tokenizer)
    infos, grams = {}, {}

    def ensure(d: int) -> None:
        if d not in infos:
            infos[d] = text_info(texts[d], tokenizer, passage=True)
            grams[d] = char_trigrams(texts[d])

    queries, pools, tops, lexical = {}, {}, {}, {}
    for q in fit_ids:
        record = by_id[q]
        queries[q] = text_info(record.query_ko, tokenizer, passage=False)
        scores = kiwi.scores(record.query_ko)
        top = [int(doc_ids[i]) for i in np.lexsort((doc_ids, -scores))[:DEPTH]]
        pool = sorted(
            (d.global_doc_id for d in record.docs_ko),
            key=lambda d: (-scores[position[d]], d),
        )
        for d in set(top) | set(pool):
            ensure(d)
        pools[q], tops[q] = pool, top
        lexical[q] = {d: float(scores[position[d]]) for d in set(top) | set(pool)}
    print(f"prepared {len(fit_ids)} fit queries", flush=True)

    results, final = {}, None
    for tau in TAUS:
        pool_labels = {
            q: families_from_pairs(len(p), pair_similarities([grams[d] for d in p]), tau)
            for q, p in pools.items()
        }
        top_labels = {
            q: families_from_pairs(len(t), pair_similarities([grams[d] for d in t]), tau)
            for q, t in tops.items()
        }
        train_rows = {}
        for q in fit_ids:
            rows, members, fams = family_rows(
                queries[q], pools[q], infos, lexical[q], pool_labels[q]
            )
            gold = set(by_id[q].gold_docs_final_global)
            train_rows[q] = (rows, [int(d in gold) for d in members], fams)
        per_query = []
        coefficients = []
        for k in range(FOLDS):
            train_q = [q for q in fit_ids if folds[q] != k and train_rows[q][0]]
            x, y = training_set(train_rows, train_q, args.mode)
            model = fit(x, y, args.mode)
            coefficients.append(model.named_steps["logisticregression"].coef_[0])
            for q in (q for q in fit_ids if folds[q] == k):
                gold = set(by_id[q].gold_docs_final_global)
                entry = {"query_id": q}
                for name, ranking, labels in (
                    ("pool", pools[q], pool_labels[q]),
                    ("top100", tops[q], top_labels[q]),
                ):
                    rows, members, _ = family_rows(queries[q], ranking, infos, lexical[q], labels)
                    scored = (
                        dict(
                            zip(
                                members,
                                model.decision_function(feature_matrix(rows)),
                                strict=True,
                            )
                        )
                        if rows
                        else {}
                    )
                    rank = {d: i for i, d in enumerate(ranking)}
                    entry[name] = {
                        "first_stage": ndcg_at_k(ranking, gold, 10),
                        "selector": ndcg_at_k(reorder(ranking, labels, scored), gold, 10),
                        "oracle": ndcg_at_k(
                            reorder_within_families(ranking, labels, oracle_key(gold, rank)),
                            gold,
                            10,
                        ),
                    }
                per_query.append(entry)
        labels_g = [groups[e["query_id"]] for e in per_query]
        summary = {}
        for name in ("pool", "top100"):
            base = np.array([e[name]["first_stage"] for e in per_query])
            sel = np.array([e[name]["selector"] for e in per_query])
            orc = np.array([e[name]["oracle"] for e in per_query])
            summary[name] = {
                "first_stage": float(base.mean()),
                "selector": float(sel.mean()),
                "oracle_within_family": float(orc.mean()),
                "selector_minus_first_stage": float((sel - base).mean()),
                "interval_95": grouped_interval(sel - base, labels_g, SEED, SAMPLES),
                "gains_regressions": [
                    int((sel - base > 1e-12).sum()),
                    int((sel - base < -1e-12).sum()),
                ],
                "headroom_captured": (
                    float((sel - base).mean() / (orc - base).mean())
                    if (orc - base).mean() > 0
                    else None
                ),
            }
        summary["mean_coefficients"] = dict(
            zip(FEATURE_NAMES, np.mean(coefficients, axis=0).tolist(), strict=True)
        )
        summary["training_rows"] = int(sum(len(v[1]) for v in train_rows.values()))
        results[str(tau)] = summary
        print(
            f"tau {tau}: "
            + json.dumps({n: summary[n]["selector_minus_first_stage"] for n in ("pool", "top100")}),
            flush=True,
        )
        if final is None or summary["top100"]["selector"] > final[1]:
            final = (tau, summary["top100"]["selector"], train_rows)

    tau, _, train_rows = final
    x, y = training_set(train_rows, [q for q in fit_ids if train_rows[q][0]], args.mode)
    model = fit(x, y, args.mode)
    scaler, logistic = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    export = {
        "stage": STAGE,
        "tau": tau,
        "feature_names": list(FEATURE_NAMES),
        "mode": args.mode,
        "scaler_mean": scaler.mean_.tolist() if scaler.with_mean else None,
        "scaler_scale": scaler.scale_.tolist(),
        "coefficients": logistic.coef_[0].tolist(),
        "intercept": float(logistic.intercept_[0]),
        "c": C,
        "training": "all fit-query record pools, multi-member families",
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "selector_model.json").write_text(json.dumps(export, indent=2) + "\n")
    summary = {
        "stage": STAGE,
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": sha256_file(args.split),
        "fit_query_count": len(fit_ids),
        "folds": FOLDS,
        "tau_selection": "max CV mean nDCG@10 on Kiwi top100 (pre-declared)",
        "selected_tau": tau,
        "mode": args.mode,
        "results": results,
        "validation_internal_dev_or_test_used": False,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
    }
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
