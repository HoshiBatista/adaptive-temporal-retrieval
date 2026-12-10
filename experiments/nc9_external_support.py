"""Disk sparse baseline and portable training-only router for frozen external evaluation."""

import json
import re
import sqlite3

import numpy as np

from temporalproof.retrieval.bm25 import Hit
from temporalproof.routing.utility import _export, _predict, feature_columns, feature_values


def build_sparse(path, texts):
    if path.exists():
        raise ValueError("sparse artifact exists")
    db = sqlite3.connect(path)
    db.execute("PRAGMA cache_size=-65536")
    db.execute("CREATE VIRTUAL TABLE docs USING fts5(content,tokenize='porter unicode61')")
    with db:
        db.executemany("INSERT INTO docs(rowid,content) VALUES (?,?)", enumerate(texts, 1))
    return db


def sparse_search(db, query, size, k=300):
    tokens = re.findall(r"[^\W_]+", query.casefold())
    expression = " OR ".join(f'"{t}"' for t in tokens)
    rows = (
        db.execute(
            "SELECT rowid,bm25(docs) FROM docs WHERE docs MATCH ? "
            "ORDER BY bm25(docs),rowid LIMIT ?",
            (expression, k),
        ).fetchall()
        if expression
        else []
    )
    hits = [Hit(i - 1, -float(score)) for i, score in rows]
    seen = {h.doc_id for h in hits}
    for i in range(size):
        if len(hits) >= min(k, size):
            break
        if i not in seen:
            hits.append(Hit(i, 0.0))
    return hits


def fit_transfer_router(rows, gains):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    names = feature_columns("full")
    x = feature_values(rows, names)
    gains = np.asarray(gains, dtype=float)
    if gains.shape != (len(rows), 3) or not np.isfinite(gains).all():
        raise ValueError("training-only three-teacher gains required")
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=1),
    ).fit(x, gains.mean(axis=1))
    params = _export(model, "linear") | {"feature_names": names}
    pred = _predict(params, x)
    if not np.allclose(pred, model.predict(x), atol=1e-12, rtol=0):
        raise ValueError("portable router parity failed")
    params.update(
        threshold=max(0.0, float(np.quantile(pred, 0.75))),
        margin_threshold=float(np.quantile([r["hybrid_relative_margin"] for r in rows], 0.25)),
    )
    return params


def route(params, rows):
    pred = _predict(params, feature_values(rows, params["feature_names"]))
    return (pred > params["threshold"]).tolist(), [
        r["hybrid_relative_margin"] < params["margin_threshold"] for r in rows
    ]


def metric_parity():
    from sklearn.metrics import ndcg_score

    from temporalproof.evaluation.metrics import ndcg_at_k

    generator = np.random.default_rng(1729)
    for _ in range(50):
        gold = set(
            generator.choice(50, size=int(generator.integers(1, 21)), replace=False).tolist()
        )
        ranking = generator.permutation(50).tolist()[:15]
        ids = sorted(set(ranking) | gold)
        truth = [[float(d in gold) for d in ids]]
        positions = {d: i for i, d in enumerate(ranking)}
        scores = [[100 - positions[d] if d in positions else -d - 1 for d in ids]]
        if not np.isclose(
            ndcg_at_k(ranking, gold, 10), ndcg_score(truth, scores, k=10), atol=1e-12
        ):
            raise ValueError("independent binary nDCG parity failed")
    return {
        "cases": 50,
        "reference": "sklearn.metrics.ndcg_score",
        "atol": 1e-12,
        "scope": "binary metric only; not official masking/tokenizer/benchmark parity",
    }


def dump_row(stream, value):
    stream.write(json.dumps(value) + "\n")
    stream.flush()
