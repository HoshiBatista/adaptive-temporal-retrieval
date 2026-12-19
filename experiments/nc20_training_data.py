"""Pure training support/mining controls for bounded encoder development studies."""

import hashlib
import json

import numpy as np
from run_nc16_candidates import field

from temporalproof.training.contrastive import Example, mine_negatives


def selected_records(lines, ids):
    """Never decode labels or QA payloads for a query outside the selected training IDs."""
    selected = {}
    for raw in lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        q = field(line, "index")
        if q in ids:
            value = json.loads(line)
            selected[q] = {
                "query": value["query_ko"].strip(),
                "gold": sorted(value["gold_docs_final_global"]),
                "record": [d["global_doc_id"] for d in value["docs_ko"]],
            }
    if set(selected) != set(ids):
        raise ValueError("selected training coverage differs")
    return selected


def mined_rows(records, lexical, text_keys, seed):
    rows = []
    for q in sorted(records):
        r = records[q]
        negatives = mine_negatives(
            q,
            lexical[q],
            set(r["gold"]),
            r["record"],
            text_keys,
            sibling_count=2,
            rank_count=5,
            max_rank=100,
            seed=seed,
        )
        if len(negatives) != 7:
            raise ValueError("fixed seven-negative width required")
        for positive in r["gold"]:
            rows.append({"query_id": q, "positive": positive, "negatives": list(negatives)})
    return rows


def batch_schedule(rows, steps=128, width=32):
    if not rows or steps < 1 or width < 2:
        raise ValueError("nonempty fixed support and positive budget required")
    order = np.random.default_rng(2729).permutation(len(rows))
    return [
        [int(order[(step * width + i) % len(order)]) for i in range(width)] for step in range(steps)
    ]


def examples(rows, records, indices):
    return [
        Example(
            r["query_id"], records[r["query_id"]]["query"], r["positive"], tuple(r["negatives"])
        )
        for r in (rows[i] for i in indices)
    ]


def hard_match(siblings, pool, cosine, lengths, forbidden_keys, text_keys, count=2):
    """Match observed base-cosine/character length only; no relevance claim for unjudged."""
    chosen, pairs = [], []
    blocked = set(forbidden_keys)
    for source in siblings[:count]:
        options = [
            d
            for d in pool
            if text_keys[d] not in blocked
            and 0.5 <= lengths[d] / lengths[source] <= 2
            and abs(cosine[d] - cosine[source]) <= 0.02
        ]
        if not options:
            return None
        target = min(
            options,
            key=lambda d: (
                abs(cosine[d] - cosine[source]),
                abs(np.log(lengths[d] / lengths[source])),
                d,
            ),
        )
        chosen.append(target)
        blocked.add(text_keys[target])
        pairs.append(
            {
                "source": source,
                "matched": target,
                "cosine_difference": float(cosine[target] - cosine[source]),
                "length_ratio": lengths[target] / lengths[source],
            }
        )
    return (chosen, pairs) if len(chosen) == count else None


def digest_rows(rows):
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
