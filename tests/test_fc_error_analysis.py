"""Gold-dependent diagnostic math, invariant pools and honest regression selection."""

import copy
import math

import pytest

from temporalproof.evaluation.fc_error_analysis import (
    ARMS,
    BUCKETS,
    analyze,
    pool_ceiling,
    verify_replay,
)


def prediction(q, ranking=None):
    row = {"query_id": q, **{arm: list(range(100)) for arm in ARMS}}
    if ranking is not None:
        row["global_fused"] = ranking
    return row


def fixture():
    # Recovery from rank21; loss from rank1; a missing positive; a partial-pool ceiling.
    promoted = [20, *range(20), *range(21, 100)]
    demoted = [*range(1, 21), 0, *range(21, 100)]
    rows = [prediction(4, promoted), prediction(2, demoted), prediction(9), prediction(1)]
    return rows, {4: {20}, 2: {0}, 9: {500}, 1: {0, 500}}, {q: "historical" for q in (4, 2, 9, 1)}


def test_pool_ceiling_normalizes_by_all_gold_and_counts_cutoff():
    assert pool_ceiling(0, 2) == 0
    assert pool_ceiling(1, 2) == pytest.approx(1 / (1 + 1 / math.log2(3)))
    assert pool_ceiling(15, 20) == 1
    assert pool_ceiling(0, 0) == 0


def test_partition_contributions_recoveries_losses_and_examples():
    result = analyze(*fixture())
    overall, buckets = result["overall"], result["opportunity_slices"]
    assert overall["queries"] == 4
    assert overall["gains_regressions_unchanged"] == [1, 1, 2]
    assert overall["recovered_zero_ndcg"] == 1
    assert overall["lost_all_top10_judged_positives"] == 1
    assert [buckets[k]["queries"] for k in BUCKETS] == [1, 1, 2]
    assert sum(v["contribution_to_overall_mean"] for v in buckets.values()) == pytest.approx(0)
    assert overall["gain_contribution_to_overall_mean"] == 0.25
    assert overall["loss_contribution_to_overall_mean"] == -0.25
    assert result["examples"]["largest_gains"][0]["fast_first_positive"] == 21
    assert result["examples"]["largest_gains"][0]["global_first_positive"] == 1
    assert result["examples"]["largest_regressions"][0]["query_id"] == 2
    assert result["examples"]["first_pool_miss"][0]["query_id"] == 9


def test_example_ties_are_stable_across_input_order():
    row = prediction(2, [20, *range(20), *range(21, 100)])
    other = copy.deepcopy(row) | {"query_id": 1}
    result = analyze([row, other], {1: {20}, 2: {20}}, {1: "historical", 2: "historical"})
    assert [r["query_id"] for r in result["examples"]["largest_gains"]] == [1, 2]
    assert result["examples"]["largest_regressions"] == []
    assert result["opportunity_slices"][BUCKETS[0]] == {"queries": 0}


@pytest.mark.parametrize(
    "corruption", ["duplicate_query", "missing_query", "duplicate_doc", "pool_change"]
)
def test_corrupt_prediction_evidence_is_rejected(corruption):
    rows, gold, categories = fixture()
    if corruption == "duplicate_query":
        rows[1] = rows[0]
    elif corruption == "missing_query":
        rows.pop()
    elif corruption == "duplicate_doc":
        rows[0]["global_fused"][0] = rows[0]["global_fused"][1]
    else:
        rows[0]["global_fused"][0] = 999
    with pytest.raises(ValueError):
        analyze(rows, gold, categories)


def test_replay_rejects_altered_original_metric_or_counts():
    result = analyze(*fixture())
    original = {
        "query_count": 4,
        "means": copy.deepcopy(result["replayed_arm_means"]),
        "contrasts": {
            "F3_global_fused_vs_fast": {"delta": 0, "gains_regressions_unchanged": [1, 1, 2]}
        },
        "category_slices_descriptive": {
            "F3_global_fused_vs_fast": {
                "historical": {
                    "queries": 4,
                    "control": result["overall"]["fast"],
                    "candidate": result["overall"]["global_fused"],
                    "delta": 0,
                }
            }
        },
    }
    verify_replay(result, original)
    changed = copy.deepcopy(original)
    changed["means"]["fast"]["ndcg_at_10"] += 0.01
    with pytest.raises(ValueError, match="replay mismatch"):
        verify_replay(result, changed)
    changed = copy.deepcopy(original)
    changed["contrasts"]["F3_global_fused_vs_fast"]["gains_regressions_unchanged"] = [2, 0, 2]
    with pytest.raises(ValueError, match="counts differ"):
        verify_replay(result, changed)


def test_committed_diagnostics_match_frozen_fc_and_partition_all_queries():
    import json
    from pathlib import Path

    from temporalproof.evaluation.fc_error_analysis import JOBS

    evidence = json.loads(Path("experiments/results/fc_error_analysis_v1.json").read_text())
    assert evidence["post_hoc"] is True
    assert evidence["new_model_inference"] is False
    assert set(evidence["jobs"]) == set(JOBS)
    for job, analysis in evidence["jobs"].items():
        fc = json.loads(Path(f"experiments/results/final_cuda_v1/{job}.json").read_text())
        verify_replay(analysis, fc["result"])
        assert analysis["predictions_sha256"] == fc["predictions_sha256"]
        overall = analysis["overall"]
        for slices in (analysis["opportunity_slices"], analysis["category_slices"]):
            assert sum(v["queries"] for v in slices.values()) == overall["queries"]
            assert sum(
                v.get("contribution_to_overall_mean", 0) for v in slices.values()
            ) == pytest.approx(overall["delta"])
            assert [
                sum(v.get("gains_regressions_unchanged", [0, 0, 0])[i] for v in slices.values())
                for i in range(3)
            ] == overall["gains_regressions_unchanged"]
        assert overall["gain_contribution_to_overall_mean"] + overall[
            "loss_contribution_to_overall_mean"
        ] == pytest.approx(overall["delta"])
