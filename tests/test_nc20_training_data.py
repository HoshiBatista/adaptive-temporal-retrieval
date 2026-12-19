import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path("experiments").resolve()))
from nc20_training_data import (  # noqa: E402
    batch_schedule,
    hard_match,
    mined_rows,
    selected_records,
)


def test_training_projection_does_not_decode_outside_query_payloads():
    selected = {
        "index": 1,
        "query_ko": " q ",
        "gold_docs_final_global": [10],
        "docs_ko": [{"global_doc_id": 10}],
    }
    rows = [json.dumps(selected), '{"index":2,"gold_docs_final_global":THIS_MUST_NOT_BE_DECODED']
    assert selected_records(rows, {1})[1]["query"] == "q"
    with pytest.raises(ValueError):
        selected_records(rows, {3})


def test_mining_changes_negatives_without_changing_query_positive_or_batch_support():
    records = {1: {"query": "q", "gold": [10, 11], "record": list(range(10, 15))}}
    lexical = {1: list(range(10, 35))}
    keys = {d: str(d) for d in range(10, 35)}
    a, b = [mined_rows(records, lexical, keys, seed) for seed in (1729, 1730)]
    assert [(r["query_id"], r["positive"]) for r in a] == [
        (r["query_id"], r["positive"]) for r in b
    ]
    assert batch_schedule(a) == batch_schedule(b)
    assert a != b
    assert all(not set(r["negatives"]) & {10, 11} and len(r["negatives"]) == 7 for r in a + b)


def test_matching_requires_similarity_length_and_alias_safeguards():
    cosine = {1: 0.8, 2: 0.81, 3: 0.79, 4: 0.2}
    lengths = {1: 100, 2: 110, 3: 120, 4: 100}
    keys = {1: "source", 2: "other", 3: "positive-alias", 4: "easy"}
    matched = hard_match(
        [1], [2, 3, 4], cosine, lengths, {"source", "positive-alias"}, keys, count=1
    )
    assert matched[0] == [2]
    assert (
        hard_match([1], [3, 4], cosine, lengths, {"source", "positive-alias"}, keys, count=1)
        is None
    )
