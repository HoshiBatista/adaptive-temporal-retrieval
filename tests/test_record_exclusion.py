import importlib.util

import pytest

from temporalproof.training.contrastive import (
    Example,
    FinetuneConfig,
    batch_layout,
    build_examples,
    mine_negatives,
)

SPEC = importlib.util.spec_from_file_location(
    "nc5_queue", "experiments/run_nc5_record_exclusion.py"
)
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)

KEYS = {1: "gold", 2: "sibling", 3: "sibling", 4: "other", 5: "sibling", 6: "last"}


def test_exclusion_blocks_ranked_record_documents_and_foreign_text_aliases():
    kwargs = {"sibling_count": 0, "rank_count": 2, "max_rank": 5, "seed": 1}
    regular = mine_negatives(0, [2, 3, 5, 4, 6], {1}, [1, 2], KEYS, **kwargs)
    assert set(regular) & {2, 3, 5}
    strict = mine_negatives(0, [2, 3, 5, 4, 6], {1}, [1, 2], KEYS, exclude_siblings=True, **kwargs)
    assert set(strict) == {4, 6}
    # Never backfill from beyond max_rank to hide insufficient support.
    short = mine_negatives(
        0, [2, 3, 5, 4, 6], {1}, [1, 2], KEYS, exclude_siblings=True, **(kwargs | {"max_rank": 3})
    )
    assert short == ()


def test_in_batch_exclusion_masks_other_queries_positives_and_negative_aliases():
    batch = [Example(0, "q0", 1, (4, 6)), Example(9, "q9", 3, (2, 5))]
    relevant = {0: {1}, 9: {3}}
    _, positives, ordinary = batch_layout(batch, relevant, KEYS)
    passages, _, strict = batch_layout(batch, relevant, KEYS, {0: [1, 2], 9: [3]})
    assert positives == [0, 1]
    assert not strict[0][0] and not strict[1][1]
    for column in (1, 4, 5):
        assert passages[column] in (2, 3, 5)
        assert not ordinary[0][column]
        assert strict[0][column]


def test_zero_quota_alone_is_not_strict_and_default_stays_legacy():
    assert not FinetuneConfig().exclude_record_siblings
    no_quota = FinetuneConfig(sibling_negatives=0, rank_negatives=3)
    args = ({0: "q"}, {0: {1}}, {0: [1, 2]}, {0: [2, 3, 5, 4, 6]}, KEYS)
    ordinary = build_examples(*args, no_quota, 1)
    strict = build_examples(*args, no_quota.model_copy(update={"exclude_record_siblings": True}), 1)
    assert len(ordinary) == len(strict) == 1
    assert set(ordinary[0].negatives) & {2, 3, 5}
    assert not set(strict[0].negatives) & {2, 3, 5}


@pytest.mark.parametrize("extra", [{"sibling_negatives": 2}, {"alias_protection": False}])
def test_incompatible_exclusion_configuration_rejected(extra):
    with pytest.raises(ValueError):
        FinetuneConfig.model_validate(
            {"exclude_record_siblings": True, "sibling_negatives": 0} | extra
        )


def test_three_frozen_configs_only_change_declared_procedure():
    from pathlib import Path

    for seed, path in queue.configurations().items():
        base = Path("configs/experiments/cuda_20261201") / (
            "r2b_e5_finetune.json" if seed == 1729 else f"seed{seed}_r2b.json"
        )
        control = FinetuneConfig.model_validate_json(base.read_text())
        strict = FinetuneConfig.model_validate_json(path.read_text())
        queue.verify_config_pair(control, strict)
        with pytest.raises(ValueError):
            queue.verify_config_pair(control, strict.model_copy(update={"batch_size": 16}))


def test_exposure_audit_counts_leakage_through_in_batch_columns():
    batch = [Example(0, "q0", 1, (4, 6)), Example(9, "q9", 3, (4, 6))]
    relevant, siblings = {0: {1}, 9: {3}}, {0: [1, 2], 9: [3]}
    ordinary = queue.exposure(batch, relevant, siblings, KEYS, FinetuneConfig(), 1)
    strict = queue.exposure(
        batch,
        relevant,
        siblings,
        KEYS,
        FinetuneConfig(sibling_negatives=0, exclude_record_siblings=True),
        1,
    )
    assert ordinary["mined_sibling_or_alias_exposures"] == 0
    assert ordinary["unmasked_sibling_or_alias_columns"] > 0
    assert strict["unmasked_sibling_or_alias_columns"] == 0
    assert (
        strict["effective_unmasked_negative_columns"]
        < ordinary["effective_unmasked_negative_columns"]
    )


def test_training_loop_passes_record_exclusions_into_loss_mask(monkeypatch):
    from temporalproof.training import contrastive

    observed = []

    class Loss:
        def detach(self):
            return self

        def cpu(self):
            return 0.25

    def loss(queries, passages, positives, mask, temperature):
        assert mask[0][1]  # Other query's positive aliases this query's sibling.
        assert not mask[0][0] and not mask[1][1]
        observed.append(mask)
        return Loss()

    monkeypatch.setattr(contrastive, "info_nce", loss)
    batch = [Example(0, "q0", 1, (4,)), Example(9, "q9", 3, (6,))]
    losses = contrastive.train_epoch(
        [batch],
        lambda *args: None,
        KEYS,
        {0: {1}, 9: {3}},
        KEYS,
        lambda value: None,
        0.05,
        excluded_by_query={0: [1, 2], 9: [3]},
    )
    assert losses == [0.25] and len(observed) == 1
