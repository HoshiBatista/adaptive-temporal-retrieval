import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path("experiments").resolve()))
from run_nc23_reference import original_auto_only  # noqa: E402


def reference(oracle_first=False):
    def metric(*args):
        raise AssertionError("original metric should not execute")

    def oracle(*args):
        raise AssertionError("original oracle should not execute")

    namespace = {"evaluate_ranking_ids": metric, "rerank_with_alpha_grid": oracle}

    def evaluate(method, callback, rows, ids, dets, dits):
        assert rows[0]["positive_ids"] == [-1]
        if oracle_first:
            namespace["rerank_with_alpha_grid"]()
        namespace["evaluate_ranking_ids"]([2, 1], rows[0]["positive_ids"], 10)
        namespace["rerank_with_alpha_grid"]()

    namespace["evaluate_2stage"] = evaluate
    return (
        SimpleNamespace(
            original_functions=namespace,
            utils=SimpleNamespace(
                to_dt=lambda value: None, extract_qet_from_query=lambda text, qit_hint: (None, None)
            ),
        ),
        metric,
        oracle,
    )


def test_original_source_stops_at_auto_boundary_and_restores_functions():
    ref, metric, oracle = reference()
    result = original_auto_only(ref, np.ones(3), [1, 2, 3], [None] * 3, [None] * 3, "query", None)
    assert result == [2, 1]
    assert ref.original_functions["evaluate_ranking_ids"] is metric
    assert ref.original_functions["rerank_with_alpha_grid"] is oracle


def test_unexpected_oracle_execution_fails_and_restores_namespace():
    ref, metric, oracle = reference(oracle_first=True)
    with pytest.raises(AssertionError, match="must never"):
        original_auto_only(ref, np.ones(3), [1, 2, 3], [None] * 3, [None] * 3, "query", None)
    assert ref.original_functions["evaluate_ranking_ids"] is metric
    assert ref.original_functions["rerank_with_alpha_grid"] is oracle
