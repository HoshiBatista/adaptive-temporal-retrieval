"""Saved-request evidence must detect missing requests and altered reported metrics."""

import copy
import importlib.util

import numpy as np
import pytest

from temporalproof.evaluation.dense_finetune import metrics
from temporalproof.evaluation.rerank_finetune import latency_summary

SPEC = importlib.util.spec_from_file_location("gfl_verify", "experiments/verify_global_latency.py")
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)


def evidence():
    cached = {q: list(range(q * 100, (q + 1) * 100)) for q in (0, 1)}
    gold = {0: {0}, 1: {100}}
    rows = [
        {
            "query_id": q,
            "method": mode,
            "fast_ranking": cached[q],
            "ranking": cached[q],
            "seconds": 0.01 * (q + 1),
            "pairs": 0 if mode == "fast" else 100,
            "routed": mode != "fast",
        }
        for q in gold
        for mode in verifier.MODES
    ]
    fc = {q: {mode: cached[q] for mode in ("fast", "var_ce", "global_fused")} for q in gold}
    summary = {"query_count": 2, "methods": {}}
    for mode in verifier.MODES:
        summary["methods"][mode] = {
            "latency": latency_summary([0.01, 0.02]),
            "sequential_requests_per_second": 2 / 0.03,
            "routed_fraction": float(mode != "fast"),
            "mean_pairs": 0.0 if mode == "fast" else 100.0,
            "quality": metrics(cached[0], gold[0]),
            "cached_batch64_candidate_mismatches": 0,
        }
    return summary, rows, gold, cached, fc


def test_saved_requests_replay_and_match_fc():
    summary, rows, gold, cached, fc = evidence()
    result = verifier.verify(summary, rows, gold, cached, fc)
    assert result["requests"] == 12
    assert result["fc_parity"]["global_fused"]["fc_validation_top100_rank_mismatches"] == 0


@pytest.mark.parametrize("corruption", ["duplicate", "quality", "latency", "candidates", "pairs"])
def test_corrupted_evidence_is_rejected(corruption):
    summary, rows, gold, cached, fc = copy.deepcopy(evidence())
    if corruption == "duplicate":
        rows[-1] = rows[0]
    elif corruption == "quality":
        summary["methods"]["global_fused"]["quality"]["ndcg_at_10"] = 0.0
    elif corruption == "latency":
        rows[-1]["seconds"] = np.nan
    elif corruption == "candidates":
        rows[-1]["ranking"] = [9999] + rows[-1]["ranking"][1:]
    else:
        rows[-1]["pairs"] = 17
    with pytest.raises(ValueError):
        verifier.verify(summary, rows, gold, cached, fc)
