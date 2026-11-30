import json

import pytest

from temporalproof.evaluation.live_gate import (
    PROTOCOL,
    load_protocol,
    method_order,
    smoke_ids,
    timing_summary,
)


def test_frozen_protocol_pins_unchanged_inference_and_primary():
    protocol = load_protocol(PROTOCOL)
    assert protocol["methods"] == ["hybrid", "always", "gated"]
    assert protocol["quality"]["primary"] == "gated minus hybrid full-qrel nDCG@10"
    assert protocol["final_test"]["expected_queries"] == 447


def test_protocol_tampering_rejected(tmp_path):
    data = json.loads(PROTOCOL.read_text())
    data["retrieval"]["rrf_offset"] = 61
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="protocol differs"):
        load_protocol(path)


def test_smoke_selection_preserves_groups_and_input_order_independence():
    ids = [1, 2, 3, 4, 5]
    groups = {1: "a", 2: "a", 3: "b", 4: "c", 5: "c"}
    selected = smoke_ids(ids, groups, 2)
    assert selected == smoke_ids(ids[::-1], groups, 2)
    assert len({groups[q] for q in selected}) == 2
    assert all(
        (q in selected) == (other in selected)
        for q in ids
        for other in ids
        if groups[q] == groups[other]
    )


def test_smoke_selection_rejects_nontrain_ids_and_duplicates():
    with pytest.raises(ValueError):
        smoke_ids([1, 2], {1: "a"}, 1)
    with pytest.raises(ValueError):
        smoke_ids([1, 1], {1: "a"}, 1)


def test_rotating_order_balances_all_three_positions():
    orders = [method_order(i) for i in range(3)]
    for position in range(3):
        assert {order[position] for order in orders} == {"hybrid", "always", "gated"}


def test_sequential_throughput_uses_total_duration():
    summary = timing_summary([10, 30])
    assert summary["mean_ms"] == 20
    assert summary["sequential_queries_per_second"] == 50
