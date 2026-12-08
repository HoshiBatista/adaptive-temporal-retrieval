from types import SimpleNamespace

import pytest

from temporalproof.evaluation.budget_pilot import prefix_fusion
from temporalproof.evaluation.selective_latency import (
    PREFIXES,
    method_order,
    selective_fusion,
    summarize,
)


def test_selective_fusion_uses_only_computed_prefix_and_matches_cached_formula():
    fast = list(range(120))
    logits = {d: float((d * 13) % 17) for d in fast[:100]}
    for k in PREFIXES:
        selected = {d: logits[d] for d in fast[:k]}
        assert selective_fusion(fast, selected, k) == prefix_fusion(fast, logits, k)
        with pytest.raises(ValueError):
            selective_fusion(fast, selected | {119: 999}, k)


def test_rotating_order_balances_positions_and_reverses_second_sweep():
    orders = [method_order(i, 0) for i in range(4)]
    for position in range(4):
        assert {o[position] for o in orders} == set(PREFIXES)
    for i in range(8):
        assert method_order(i, 1) == method_order(i, 0)[::-1]


def test_trace_analysis_detects_real_rank_and_logit_drift():
    fast = list(range(100))
    cached = {7: {"rankings": {"fast": fast}, "ce_logits": {str(d): 0 for d in fast}}}
    records = {7: SimpleNamespace(gold_docs_final_global=[9])}
    traces = []
    for sweep in (0, 1):
        for k in PREFIXES:
            logits = {d: 100.0 if d == 9 else 0.0 for d in fast[:k]}
            traces.append(
                {
                    "query_id": 7,
                    "sweep": sweep,
                    "k": k,
                    "seconds": 0.01,
                    "logits": list(logits.values()),
                    "ranking": selective_fusion(fast, logits, k),
                }
            )
    result = summarize(traces, cached, records)
    for k in PREFIXES:
        row = result[str(k)]
        assert row["requests"] == 2
        assert row["exact_full_rank_matches_vs_cached"] == 0
        assert row["max_abs_prefix_logit_difference_vs_cached"] == 100
        assert row["mean_ndcg_delta_vs_cached"] > 0
        assert row["sweep2_exact_full_rank_matches_vs_sweep1"] == 1
    with pytest.raises(ValueError, match="coverage"):
        summarize(traces[:-1], cached, records)
