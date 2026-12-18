"""Equivalent FTS5 top-k with rank streaming, bounded SQL time and durable query cache."""

import hashlib
import json
import re
import time

from temporalproof.retrieval.bm25 import Hit


def search(db, query, size, k=300, seconds=10):
    if seconds <= 0 or k <= 0:
        raise ValueError("positive deadline and cutoff required")
    deadline = time.monotonic() + seconds
    db.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
    expression = " OR ".join(f'"{t}"' for t in re.findall(r"[^\W_]+", query.casefold()))
    rows = []
    cursor = None
    try:
        if expression:
            cursor = db.execute(
                "SELECT rowid,rank FROM docs WHERE docs MATCH ? ORDER BY rank", (expression,)
            )
            boundary = None
            for rowid, score in cursor:
                if time.monotonic() > deadline:
                    raise TimeoutError("sparse query deadline")
                if len(rows) >= k and score != boundary:
                    break
                rows.append((rowid, score))
                if len(rows) == k:
                    boundary = score
    finally:
        if cursor is not None:
            cursor.close()
        db.set_progress_handler(None, 0)
    rows.sort(key=lambda r: (r[1], r[0]))
    hits = [Hit(i - 1, -float(score)) for i, score in rows[:k]]
    seen = {h.doc_id for h in hits}
    for i in range(size):
        if len(hits) >= min(k, size):
            break
        if i not in seen:
            hits.append(Hit(i, 0.0))
    return hits


def cached_queries(db, examples, size, path, identity, seconds=10):
    meta = path.with_suffix(".identity.json")
    if meta.exists():
        if json.loads(meta.read_text()) != identity:
            raise ValueError("sparse cache identity drift")
    else:
        if path.exists():
            raise ValueError("cache without provenance")
        with meta.open("x") as f:
            json.dump(identity, f)
    cached = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["query_id"] in cached:
                raise ValueError("duplicate cached query")
            cached[r["query_id"]] = r
    expected = {e.id: hashlib.sha256(e.query.encode()).hexdigest() for e in examples}
    if not set(cached) <= set(expected):
        raise ValueError("foreign cached query")
    with path.open("a") as f:
        for i, e in enumerate(examples):
            if e.id in cached:
                if cached[e.id]["query_sha256"] != expected[e.id]:
                    raise ValueError("query text changed")
                continue
            started = time.monotonic()
            hits = search(db, e.query, size, seconds=seconds)
            r = {
                "query_id": e.id,
                "query_sha256": expected[e.id],
                "hits": [[h.doc_id, h.score] for h in hits],
                "seconds": time.monotonic() - started,
            }
            f.write(json.dumps(r) + "\n")
            f.flush()
            cached[e.id] = r
            print(f"sparse {i + 1}/{len(examples)} {r['seconds']:.3f}s", flush=True)
    return {e.id: [Hit(d, s) for d, s in cached[e.id]["hits"]] for e in examples}
