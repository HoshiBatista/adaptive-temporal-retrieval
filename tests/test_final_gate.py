import json

import pytest

from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.live_gate import (
    PROTOCOL,
    evaluation_selection,
    quality_summary,
)
from temporalproof.evaluation.qet_ablation import ALL_METRICS


def fixture_split():
    return SplitManifest(
        dataset_sha256="a" * 64,
        seed=1729,
        audit={},
        groups={"train": [[1, 2], [3]], "validation": [[4]], "test": [[5, 6], [7]]},
    )


def test_final_selection_includes_all_queries_and_entire_groups():
    split = fixture_split()
    ids, groups = evaluation_selection(split, [1, 2], [], final_test=True, expected_count=3)
    assert ids == [5, 6, 7]
    assert groups[5] == groups[6] and groups[7] != groups[5]
    assert not {groups[q] for q in ids} & {groups[q] for q in (1, 2, 3, 4)}


def test_final_selection_rejects_smaller_or_changed_test_partition():
    with pytest.raises(ValueError, match="every frozen query"):
        evaluation_selection(fixture_split(), [1], [], final_test=True, expected_count=2)


def test_final_selection_rejects_held_out_fitting_ids():
    with pytest.raises(ValueError, match="belong to train"):
        evaluation_selection(fixture_split(), [5], [], final_test=True, expected_count=3)


def test_actual_frozen_test_selection_has_no_fit_or_validation_queries():
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    protocol = json.loads(PROTOCOL.read_text())
    ids, groups = evaluation_selection(split, protocol["fit_query_ids"], [], final_test=True)
    assert ids == split.query_ids("test") and len(ids) == 447
    assert not set(ids) & set(split.query_ids("validation"))
    assert not {groups[q] for q in ids} & {groups[q] for q in protocol["fit_query_ids"]}


def test_quality_summary_retains_primary_and_secondary_contrasts():
    baseline = {m: 0.5 for m in ALL_METRICS}
    always = {**baseline, "ndcg_at_10": 0.75}
    rows = [
        {"query_id": 1, "route": False, "baseline": baseline, "always": always, "gated": baseline}
    ]
    summary = quality_summary(rows, {1: "group"})
    assert summary["metrics"]["gated_vs_baseline"]["ndcg_at_10"]["delta"] == 0
    assert summary["metrics"]["always_vs_baseline"]["ndcg_at_10"]["delta"] == 0.25
    assert summary["metrics"]["gated_vs_always"]["ndcg_at_10"]["delta"] == -0.25
    assert summary["method_means"]["gated"]["recall_at_100"] == 0.5
