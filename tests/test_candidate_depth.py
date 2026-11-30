import pytest

from temporalproof.evaluation.candidate_depth import coverage, fuse_depths
from temporalproof.retrieval.bm25 import Hit


def test_expanded_branch_overlap_can_replace_candidates_at_same_budget():
    lexical = [Hit(i, 1.0) for i in range(300)]
    semantic = [Hit(i, 1.0) for i in [*range(300, 400), *range(200, 300), *range(400, 500)]]
    arms = fuse_depths(lexical, semantic, 60)
    assert all(len(hits) == len({h.doc_id for h in hits}) == 100 for hits in arms.values())
    assert 200 not in {hit.doc_id for hit in arms[100]}
    assert 200 in {hit.doc_id for hit in arms[300]}
    with pytest.raises(ValueError, match="expanded depth"):
        fuse_depths(lexical, semantic[:100], 60)


def test_coverage_counts_new_and_displaced_positives_independently():
    assert coverage(set(), {3})["rescued"] == 1
    assert coverage({2}, set())["lost_all"] == 1
    assert coverage({1, 2}, {2, 3}) == {
        "baseline_zero": 0,
        "expanded_zero": 0,
        "rescued": 0,
        "lost_all": 0,
        "added_positives": 1,
        "removed_positives": 1,
    }
