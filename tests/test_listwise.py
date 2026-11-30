import json
import math

import pytest

from temporalproof.data.timelyqa import DatasetError, Document, QueryRecord
from temporalproof.evaluation.dense_finetune import contrast
from temporalproof.evaluation.rerank_finetune import (
    latency_summary,
    load_first_stage,
    pool_contrast_rows,
    pool_ndcg,
)
from temporalproof.training.contrastive import Example
from temporalproof.training.listwise import (
    RerankConfig,
    full_width,
    group_pairs,
    rerank,
)


def test_group_pairs_put_positive_first_in_each_group():
    batch = [Example(0, "q0", 1, (2, 3)), Example(1, "q1", 4, (5, 6))]
    queries, passages, width = group_pairs(batch)
    assert width == 3
    assert passages == [1, 2, 3, 4, 5, 6]
    assert queries == ["q0"] * 3 + ["q1"] * 3


def test_group_pairs_reject_ragged_groups():
    with pytest.raises(ValueError, match="equal"):
        group_pairs([Example(0, "q", 1, (2,)), Example(1, "q", 3, (4, 5))])


def test_full_width_drops_short_groups():
    examples = [Example(0, "q", 1, (2, 3)), Example(1, "q", 4, (5,))]
    assert full_width(examples) == [examples[0]]


def test_listwise_loss_is_cross_entropy_with_positive_first():
    torch = pytest.importorskip("torch")
    from temporalproof.training.listwise import listwise_loss

    logits = torch.tensor([2.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    loss = listwise_loss(logits, 3)
    first = -math.log(math.e**2 / (math.e**2 + 2))
    second = -math.log(1 / (1 + math.e + 1))
    assert float(loss) == pytest.approx((first + second) / 2)


def test_rerank_reorders_head_keeps_tail_and_breaks_ties_by_first_stage():
    assert rerank([10, 11, 12, 13], [0.5, 0.9, 0.5], 3) == [11, 10, 12, 13]


@pytest.mark.parametrize("scores", [[1.0], [1.0, float("nan")]])
def test_rerank_rejects_misaligned_or_nonfinite_scores(scores):
    with pytest.raises(ValueError):
        rerank([1, 2], scores, 2)


def test_pool_ndcg_scores_record_local_versions():
    docs = [Document(global_doc_id=i, text=str(i)) for i in (1, 2, 3)]
    record = QueryRecord(
        index=0,
        category="c",
        query_ko="q",
        answer="a",
        docs_ko=docs,
        gold_docs_final=[1],
        gold_docs_final_global=[2],
    )
    assert pool_ndcg(record, [0.1, 0.9, 0.2]) == {
        "pool_ndcg_at_10": 1.0,
        "pool_success_at_1": 1.0,
    }
    assert pool_ndcg(record, [0.9, 0.1, 0.2])["pool_success_at_1"] == 0.0


def test_latency_summary_reports_milliseconds():
    summary = latency_summary([0.1, 0.2, 0.3])
    assert summary["mean_ms"] == pytest.approx(200.0)
    assert summary["queries"] == 3


def _r2b(tmp_path, *, smoke=False, seed=1729, ids=(1, 2)):
    summary = {
        "stage": "R2b",
        "smoke": smoke,
        "config": {"seed": seed, "internal_dev_modulus": 10, "candidate_depth": 300},
        "selected_epoch": 1,
        "selected_checkpoint_sha256": "0" * 64,
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    lines = [json.dumps({"query_id": q, "ranking": [q * 10, q * 10 + 1]}) for q in ids]
    (tmp_path / "candidates_e5_ft_hybrid.jsonl").write_text("\n".join(lines) + "\n")
    return tmp_path


def test_first_stage_loads_frozen_candidates(tmp_path):
    loaded = load_first_stage(_r2b(tmp_path), {1, 2}, RerankConfig())
    assert loaded["candidates"] == {1: [10, 11], 2: [20, 21]}
    assert len(loaded["candidates_sha256"]) == 64


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [({"smoke": True}, {1, 2}), ({"seed": 7}, {1, 2}), ({}, {1, 2, 3})],
)
def test_first_stage_refuses_smoke_mismatched_dev_or_queries(tmp_path, kwargs, expected):
    with pytest.raises(DatasetError):
        load_first_stage(_r2b(tmp_path, **kwargs), expected, RerankConfig())


def test_pool_rows_feed_the_shared_contrast():
    rows = [
        {
            "query_id": q,
            "pool": {
                "ce_ft": {"pool_ndcg_at_10": ft, "pool_success_at_1": 1.0},
                "ce_zero_shot": {"pool_ndcg_at_10": zs, "pool_success_at_1": 0.0},
            },
        }
        for q, ft, zs in ((0, 0.9, 0.5), (1, 0.7, 0.7))
    ]
    result = contrast(pool_contrast_rows(rows), ["g0", "g1"], "ce_ft", "ce_zero_shot", 1)
    assert result["ndcg_at_10"]["delta"] == pytest.approx(0.2)
    assert result["success_at_1"]["delta"] == 1.0
    assert result["ndcg_gains_regressions_unchanged"] == [1, 0, 1]
