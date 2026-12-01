import numpy as np
import pytest

from temporalproof.evaluation.var_components import component_rankings, shuffled_logits


def rank(head, labels, scores, alpha=0.25):
    return component_rankings(head, labels, scores, alpha=alpha, touch_top=2, min_size=2)


def test_family_constraint_preserves_family_positions_with_shared_logits():
    head = [10, 20, 30, 40, 50]
    labels = [0, 1, 0, 1, 2]
    scores = {10: 0.0, 20: 1.0, 30: 4.0, 40: 3.0, 50: 10.0}
    arms = rank(head, labels, scores)
    assert arms["global_ce"] == [50, 30, 40, 20, 10]
    assert arms["family_ce"] == [30, 40, 10, 20, 50]
    assert arms["family_fast_only"] == head
    for name in ("family_ce", "family_fused"):
        assert set(arms[name][i] for i in [0, 2]) == {10, 30}
        assert set(arms[name][i] for i in [1, 3]) == {20, 40}
        assert arms[name][4] == 50


def test_two_member_z_fusion_at_quarter_weight_cannot_change_fast_order():
    # Even interleaved/non-contiguous positions: both z-differences have magnitude2.
    head = [10, 20, 30, 40]
    labels = [0, 1, 0, 1]
    rng = np.random.default_rng(42)
    for _ in range(50):
        scores = dict(zip(head, rng.normal(size=4), strict=True))
        assert rank(head, labels, scores)["family_fused"] == head


def test_ce_only_and_zero_weight_boundaries_and_stable_ties():
    head = [1, 2, 3]
    labels = [0, 0, 0]
    scores = {1: 0.0, 2: 1.0, 3: 2.0}
    assert rank(head, labels, scores, 1.0)["family_fused"] == [3, 2, 1]
    assert rank(head, labels, scores, 0.0)["family_fused"] == head
    assert rank(head, labels, dict.fromkeys(head, 1.0))["family_ce"] == head


@pytest.mark.parametrize(
    "head,labels,ce",
    [
        ([1, 1], [0, 0], {1: 1.0}),
        ([1, 2], [0], {1: 1.0, 2: 2.0}),
        ([1, 2], [0, 0], {1: 1.0}),
        ([1, 2], [0, 0], {1: 1.0, 2: float("nan")}),
    ],
)
def test_component_controls_refuse_misaligned_or_nonfinite_scores(head, labels, ce):
    with pytest.raises(ValueError):
        rank(head, labels, ce)


def test_shuffle_is_deterministic_within_family_and_changes_by_replicate():
    head = list(range(12))
    labels = [0] * 6 + [1] * 6
    scores = {d: float(d) for d in head}
    a = shuffled_logits(head, labels, scores, seed=1729, query_id=12, replicate=0)
    assert a == shuffled_logits(head, labels, scores, seed=1729, query_id=12, replicate=0)
    b = shuffled_logits(head, labels, scores, seed=1729, query_id=12, replicate=1)
    assert a != b
    for lab in (0, 1):
        ids = [d for d, label in zip(head, labels, strict=True) if label == lab]
        assert sorted(a[d] for d in ids) == sorted(scores[d] for d in ids)


def test_ablation_persists_all_controls_before_metrics_and_scores_each_head_once(
    tmp_path, monkeypatch
):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import temporalproof.evaluation.var_components as module
    import temporalproof.retrieval.portable_reranker as adapter

    config = module.ComponentConfig.model_validate_json(
        Path("configs/experiments/var_components_cuda_v1.json").read_text()
    )
    config = config.model_copy(
        update={
            "shuffle_replicates": 3,
            "bootstrap_samples": 100,
            "paths": {"r3_summary": str(tmp_path / "summary.json")},
        }
    )
    ids = [1, 2]
    head = [10, 20, 30, 40]
    labels = [0, 0, 0, 0]
    ce = {10: 0.0, 20: 1.0, 30: 2.0, 40: 3.0}
    candidates = {q: head for q in ids}
    by_id = {q: SimpleNamespace(query_ko=f"query {q}", gold_docs_final_global=[10]) for q in ids}
    ranks = rank(head, labels, ce)["family_fused"]
    reference = {q: {"0.25": ranks} for q in ids}
    (tmp_path / "internal_dev_per_query.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "query_id": q,
                    "ce_ft": {"ndcg_at_10": module.ndcg_at_k([40, 30, 20, 10], {10}, 10)},
                }
            )
            + "\n"
            for q in ids
        )
    )
    calls = []

    class Model:
        weights_sha256 = config.r3_weights_sha256

        def __init__(self, *args, **kwargs):
            pass

        def score(self, query, texts, **kwargs):
            calls.append((query, len(texts)))
            return np.arange(len(texts), dtype=float), 0.001

        def release_cache(self):
            pass

    monkeypatch.setattr(adapter, "PortableCrossEncoder", Model)
    old = module.ndcg_at_k

    def checked(*args, **kwargs):
        path = tmp_path / "predictions.jsonl"
        assert path.exists() and len(path.read_text().splitlines()) == 2
        return old(*args, **kwargs)

    monkeypatch.setattr(module, "ndcg_at_k", checked)
    inputs = (
        ids,
        by_id,
        {d: str(d) for d in head},
        {},
        {1: "g1", 2: "g2"},
        candidates,
        reference,
        {},
        {q: (head, labels, {0}) for q in ids},
    )
    summary = module.ablation(config, inputs, tmp_path)
    assert len(calls) == 2 and all(count == 4 for _, count in calls)
    assert not any(summary["parity"].values())
    assert set(summary["contrasts"]) == {"fusion", "family_constraint", "ce_signal"}
