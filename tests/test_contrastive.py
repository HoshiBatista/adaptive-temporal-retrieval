import math

import numpy as np
import pytest

from temporalproof.evaluation.dense_finetune import contrast, dense_rankings, fuse, metrics
from temporalproof.retrieval.bm25 import Hit
from temporalproof.training.contrastive import (
    Example,
    FinetuneConfig,
    batch_layout,
    build_examples,
    internal_dev_groups,
    make_batches,
    mine_negatives,
)

KEYS = {1: "gold", 2: "gold", 3: "a", 4: "b", 5: "c", 6: "d", 7: "e"}


def test_negatives_exclude_positives_and_text_aliases():
    chosen = mine_negatives(
        0, [2, 1, 3, 4, 5], {1}, [2, 6], KEYS, sibling_count=1, rank_count=3, max_rank=5, seed=1
    )
    assert chosen[0] == 6  # alias 2 is never a sibling negative
    assert set(chosen) == {6, 3, 4, 5}
    assert 1 not in chosen and 2 not in chosen


def test_missing_siblings_are_filled_from_ranked_candidates_within_max_rank():
    chosen = mine_negatives(
        0, [3, 4, 5, 6, 7], {1}, [], KEYS, sibling_count=2, rank_count=1, max_rank=3, seed=1
    )
    assert len(chosen) == 3 and set(chosen) <= {3, 4, 5}


def test_negative_mining_is_deterministic_and_seed_dependent():
    args = (0, [3, 4, 5, 6, 7], {1}, [], KEYS)
    kw = {"sibling_count": 0, "rank_count": 2, "max_rank": 5}
    assert mine_negatives(*args, **kw, seed=3) == mine_negatives(*args, **kw, seed=3)
    draws = {mine_negatives(*args, **kw, seed=s) for s in range(10)}
    assert len(draws) > 1


def test_examples_cover_every_positive_with_shared_negatives():
    config = FinetuneConfig(sibling_negatives=0, rank_negatives=2)
    examples = build_examples(
        {0: "q"}, {0: {1, 3}}, {0: []}, {0: [4, 5, 6, 7]}, KEYS, config, epoch=1
    )
    assert [e.positive for e in examples] == [1, 3]
    assert examples[0].negatives == examples[1].negatives
    assert not set(examples[0].negatives) & {1, 2, 3}


def test_batches_partition_examples_deterministically():
    examples = [Example(i, "q", i, ()) for i in range(7)]
    first = make_batches(examples, 3, 1, 1)
    assert [len(b) for b in first] == [3, 3, 1]
    assert sorted(e.query_id for b in first for e in b) == list(range(7))
    assert first == make_batches(examples, 3, 1, 1)


def test_batch_mask_hides_other_positives_and_aliases_but_not_own_positive():
    batch = [Example(0, "q0", 1, (4,)), Example(0, "q0", 3, (2,)), Example(9, "q9", 5, (1,))]
    relevant = {0: {1, 3}, 9: {5}}
    passages, positives, mask = batch_layout(batch, relevant, KEYS)
    assert passages == [1, 3, 5, 4, 2, 1]
    assert positives == [0, 1, 2]
    # Row 0: own positive kept; the other positive (3), alias (2) and duplicate 1 hidden.
    assert mask[0] == [False, True, False, False, True, True]
    assert mask[1] == [True, False, False, False, True, True]
    assert mask[2] == [False, False, False, False, False, False]


def test_info_nce_matches_manual_cross_entropy_with_mask():
    torch = pytest.importorskip("torch")
    from temporalproof.training.contrastive import info_nce

    q = torch.tensor([[1.0, 0.0]])
    p = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    loss = info_nce(q, p, [0], [[False, False, True]], temperature=1.0)
    expected = -math.log(math.e / (math.e + 1))
    assert float(loss) == pytest.approx(expected)


def test_internal_dev_keeps_groups_whole_and_is_stable():
    groups = [[i, i + 1000] for i in range(200)]
    dev = internal_dev_groups(groups, 1729, 10)
    assert dev == internal_dev_groups(groups, 1729, 10)
    assert all((g[0] in dev) == (g[1] in dev) for g in groups)
    assert 0 < len(dev) < 400


def test_dense_rankings_sort_by_score_then_id():
    queries = np.array([[1.0, 0.0]], dtype=np.float32)
    corpus = np.array([[0.5, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    hits = dense_rankings(queries, corpus, np.array([7, 9, 8]), 3)
    assert [h.doc_id for h in hits[0]] == [8, 9, 7]


def test_fusion_and_contrast_helpers():
    config = FinetuneConfig(candidate_depth=3)
    fused = fuse([Hit(1, 1.0), Hit(2, 0.5)], [Hit(2, 1.0), Hit(3, 0.5)], config)
    assert fused == [2, 1, 3]
    rows = [
        {"query_id": 0, "a": metrics([1, 2], {2}), "b": metrics([2, 1], {2})},
        {"query_id": 1, "a": metrics([5], {6}), "b": metrics([5], {6})},
    ]
    result = contrast(rows, ["g0", "g1"], "b", "a", 1)
    assert result["ndcg_at_10"]["delta"] > 0
    assert result["ndcg_gains_regressions_unchanged"] == [1, 0, 1]


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        FinetuneConfig.model_validate({"unknown": 1})


def test_default_config_keeps_r2b_behaviour_and_validates_stop_epoch():
    config = FinetuneConfig()
    assert config.alias_protection and config.stop_after_epoch is None
    assert FinetuneConfig(max_epochs=3, stop_after_epoch=1).stop_after_epoch == 1
    with pytest.raises(ValueError):
        FinetuneConfig(max_epochs=2, stop_after_epoch=3)


def test_alias_ablation_lets_text_copies_become_negatives():
    protected = FinetuneConfig().training_key(KEYS)
    unprotected = FinetuneConfig(alias_protection=False).training_key(KEYS)
    assert protected == KEYS
    kwargs = {"sibling_count": 0, "rank_count": 6, "max_rank": 10, "seed": 1}
    ranking = [2, 3, 4, 5, 6, 7]
    assert 2 not in mine_negatives(0, ranking, {1}, [], protected, **kwargs)
    assert 2 in mine_negatives(0, ranking, {1}, [], unprotected, **kwargs)
    assert 1 not in mine_negatives(0, [1, *ranking], {1}, [], unprotected, **kwargs)


def test_in_batch_only_ablation_builds_examples_without_negatives_and_a_valid_loss():
    torch = pytest.importorskip("torch")
    from temporalproof.training.contrastive import info_nce

    config = FinetuneConfig(sibling_negatives=0, rank_negatives=0)
    examples = build_examples(
        {0: "q0", 9: "q9"},
        {0: {1}, 9: {5}},
        {0: [3], 9: [4]},
        {0: [3, 4], 9: [3, 6]},
        KEYS,
        config,
        epoch=1,
    )
    assert all(e.negatives == () for e in examples)
    passages, positives, mask = batch_layout(examples, {0: {1}, 9: {5}}, KEYS)
    assert passages == [1, 5] and positives == [0, 1]
    loss = info_nce(torch.eye(2), torch.eye(2), positives, mask, 0.05)
    assert torch.isfinite(loss)
