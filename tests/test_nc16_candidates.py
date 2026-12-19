import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path("experiments").resolve()))
from nc16_candidates import balanced_pool  # noqa: E402
from run_nc16_candidates import field  # noqa: E402


def test_balanced_pool_reserves_prefix_and_equal_additional_source_budgets():
    sparse, dense = list(range(100)), list(range(100, 200))
    baseline = sparse[:10] + dense[:90]
    result = balanced_pool(sparse, dense, baseline)
    assert result[:10] == baseline[:10]
    assert len(result) == len(set(result)) == 100
    assert len(set(result[10:]) & set(sparse)) == 45
    assert len(set(result[10:]) & set(dense)) == 45


def test_overlap_is_deduplicated_and_order_is_deterministic():
    ranking = list(range(100))
    assert balanced_pool(ranking, ranking, ranking) == ranking
    assert balanced_pool(ranking, ranking[::-1], ranking) == balanced_pool(
        ranking, ranking[::-1], ranking
    )


def test_invalid_or_ambiguous_inputs_fail_before_allocation():
    ranking = list(range(100))
    with pytest.raises(ValueError, match="unique"):
        balanced_pool([1] * 100, ranking, ranking)
    with pytest.raises(ValueError, match="outside"):
        balanced_pool(ranking, ranking, list(range(200, 300)))
    with pytest.raises(ValueError, match="dimensions"):
        balanced_pool(ranking, ranking, ranking, protected=100)


def test_common_corpus_projection_does_not_decode_qa_or_gold():
    source = '{"index": 7, "docs_ko": [{"text": "passage"}], "gold_docs_final_global": INVALID}'
    assert field(source, "index") == 7
    assert field(source, "docs_ko") == [{"text": "passage"}]
    with pytest.raises(ValueError, match="unsupported"):
        field(source, "answer")
