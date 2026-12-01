import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from temporalproof.routing.adaptive import FEATURE_NAMES
from temporalproof.routing.utility import (
    feature_columns,
    feature_values,
    fit_policy,
    predeep_decisions,
    serial_decisions,
)
from temporalproof.training.nested_plan import make_plan, restricted_gold, validate_plan


def synthetic_features(count=40):
    rng = np.random.default_rng(42)
    return [
        {
            n: float(v)
            for n, v in zip(FEATURE_NAMES, rng.normal(size=len(FEATURE_NAMES)), strict=True)
        }
        for _ in range(count)
    ]


def settings(**kwargs):
    return SimpleNamespace(
        seed=1729,
        ridge_alpha=1.0,
        logistic_c=1.0,
        budgets=(0.1, 0.25, 0.5),
        primary_budget=0.25,
        bootstrap_samples=100,
        **kwargs,
    )


def test_group_partition_covers_each_inner_score_once_and_excludes_outer_from_all_fits():
    groups = [[i, i + 100] for i in range(20)]
    plan = make_plan(groups)
    assert plan == make_plan(list(reversed(groups)))
    validate_plan(plan)
    seen = []
    for fold in plan["folds"][:-1]:
        assert not set(fold["fit_ids"]) & set(plan["outer_ids"])
        assert not set(fold["score_ids"]) & set(plan["outer_ids"])
        seen.extend(fold["score_ids"])
    assert sorted(seen) == plan["router_fit_ids"]
    assert set(plan["folds"][-1]["fit_ids"]) == set(plan["router_fit_ids"])


@pytest.mark.parametrize("mutation", ["score_overlap", "outer_in_inner", "duplicate_score"])
def test_plan_rejects_leakage_and_duplicate_targets(mutation):
    plan = make_plan([[i, i + 100] for i in range(20)])
    if mutation == "score_overlap":
        plan["folds"][0]["fit_ids"].append(plan["folds"][0]["score_ids"][0])
    elif mutation == "outer_in_inner":
        plan["folds"][0]["fit_ids"].append(plan["outer_ids"][0])
    else:
        plan["folds"][0]["score_ids"].append(plan["folds"][0]["score_ids"][0])
    with pytest.raises(ValueError):
        validate_plan(plan)


def test_restricted_gold_never_reads_nonfit_record_labels():
    class Forbidden:
        @property
        def gold_docs_final_global(self):
            pytest.fail("held fold label read during fit")

    records = {1: SimpleNamespace(gold_docs_final_global=[10]), 2: Forbidden()}
    assert restricted_gold(records, [1]) == {1: {10}}


@pytest.mark.parametrize("kind", ["full", "no_temporal"])
def test_portable_gain_cost_models_and_feature_whitelist(kind):
    rows = synthetic_features()
    rows[0]["dense_margin"] = None
    for row in rows:
        row["hybrid_normalized_entropy"] = None  # preserve empty column behavior
    gains = np.array([0.1, -0.05] * 20)
    cost = np.linspace(0.01, 0.1, 40)
    model = fit_policy(rows, gains, cost, kind=kind, config=settings())
    assert model["feature_names"] == feature_columns(kind)
    if kind == "no_temporal":
        assert not {
            "query_explicit_date_count",
            "explicit_year_count",
            "top10_query_date_match_fraction",
        } & set(model["feature_names"])
    models = {
        "arms": {"family_fused": {"full": model, "no_temporal": model}},
        "density_thresholds": {"0.1": 1.0, "0.25": 0.5, "0.5": 0.0},
    }
    decisions = predeep_decisions(models, rows, list(range(40)))
    for policies in decisions["family_fused"].values():
        assert policies["utility"].sum() == policies["density_matched_calls"].sum()
        assert policies["utility"].sum() == policies["logistic_matched_calls"].sum()
    altered = [dict(row, gold_grade=999, deep_score=-999, actual_cost_seconds=999) for row in rows]
    for budget, policies in decisions["family_fused"].items():
        other = predeep_decisions(models, altered, list(range(40)))["family_fused"][budget]
        for name, value in policies.items():
            np.testing.assert_array_equal(value, other[name])
    with pytest.raises(ValueError, match="pre-deep"):
        feature_values(rows, ["deep_score"])


def test_fit_policy_rejects_realized_cost_as_invalid_target_and_one_class():
    rows = synthetic_features(4)
    with pytest.raises(ValueError):
        fit_policy(
            rows, [0.1, -0.1, 0.1, -0.1], [0.1, 0.0, 0.1, 0.1], kind="full", config=settings()
        )
    with pytest.raises(ValueError, match="both positive"):
        fit_policy(rows, [0.1] * 4, [0.1] * 4, kind="full", config=settings())


def test_router_fit_reads_only_inner_outcomes(tmp_path, monkeypatch):
    import temporalproof.evaluation.nested_router as module

    plan = make_plan([[i] for i in range(30)])
    features = synthetic_features(30)
    touched = []

    def load(config, plan, name):
        assert name != "outer"
        touched.append(name)
        folder = tmp_path / name
        folder.mkdir()
        (folder / "summary.json").write_text("{}")
        fold = next(f for f in plan["folds"] if f["name"] == name)
        rows = [
            {
                "query_id": q,
                "features": features[q],
                "quality": {
                    "fast": {"ndcg_at_10": 0.5},
                    "global_fused": {"ndcg_at_10": 0.6 if q % 2 else 0.4},
                    "family_fused": {"ndcg_at_10": 0.55 if q % 2 else 0.45},
                },
                "cost_seconds": {"global_fused": 0.2, "family_fused": 0.05},
            }
            for q in fold["score_ids"]
        ]
        return rows, {}

    monkeypatch.setattr(module, "load_fold", load)
    config = settings(inner_splits=4, root=str(tmp_path), plan_sha256="a" * 64)
    model, summary = module.fit_from_inner(config, plan)
    assert touched == ["inner0", "inner1", "inner2", "inner3"]
    assert summary["outer_outcomes_read"] is False
    assert summary["queries"] == len(plan["router_fit_ids"])
    assert not (tmp_path / "outer").exists()
    assert set(model["arms"]) == set(module.ARMS)


def test_fold_scoring_persists_routes_and_predictions_before_label_access(tmp_path):
    import temporalproof.evaluation.nested_fold as module

    ids = [1, 2]
    head = [10, 20, 30, 40]
    features = {q: synthetic_features(2)[i] for i, q in enumerate(ids)}

    class Record:
        query_ko = "query"

        @property
        def gold_docs_final_global(self):
            assert (tmp_path / "predictions.jsonl").exists()
            return [10]

    calls = []

    class Model:
        def score(self, query, texts, **kwargs):
            assert (tmp_path / "predeep.jsonl").exists()
            assert not (tmp_path / "outcomes.jsonl").exists()
            calls.append(len(texts))
            return np.arange(len(texts), dtype=float), 0.001

    config = SimpleNamespace(family_depth=4, alpha=0.25, tau=0.5, touch_top=2, min_family_size=2)
    r3 = SimpleNamespace(pair_max_length=32, inference_batch_size=4)
    result = module.score_fold(
        Model(),
        ids,
        {q: Record() for q in ids},
        {d: "same shared document text" for d in head},
        {q: head for q in ids},
        features,
        config,
        r3,
        tmp_path,
    )
    assert calls == [4, 4, 4, 4]
    assert result["queries"] == 2
    assert len((tmp_path / "outcomes.jsonl").read_text().splitlines()) == 2


def test_evaluation_checks_predeep_replay_and_four_adjusted_primary_contrasts():
    import temporalproof.evaluation.nested_router as module

    features = synthetic_features(40)
    config = settings()
    params = fit_policy(
        features, [0.1, -0.05] * 20, np.linspace(0.01, 0.1, 40), kind="full", config=config
    )
    model = {
        "arms": {arm: {"full": params, "no_temporal": params} for arm in module.ARMS},
        "density_thresholds": {"0.1": 1.0, "0.25": 0.5, "0.5": 0.0},
    }
    ids = list(range(4))
    subset = features[:4]
    decisions = predeep_decisions(model, subset, ids)
    rows = [
        {
            "query_id": q,
            "features": subset[q],
            "quality": {
                "fast": {
                    "ndcg_at_10": 0.5,
                    "recall_at_10": 0.5,
                    "recall_at_100": 0.8,
                    "recall_at_300": 0.9,
                },
                **{
                    arm: {"ndcg_at_10": 0.6 if q % 2 else 0.4, "recall_at_10": 0.5}
                    for arm in module.ARMS
                },
            },
            "cost_seconds": {arm: 0.1 for arm in module.ARMS},
            "pairs": {arm: 10 for arm in module.ARMS},
            "decisions": serial_decisions(decisions, q),
        }
        for q in ids
    ]
    plan = {"outer_ids": ids, "group_of": {str(q): q for q in ids}}
    result = module.evaluate_policies(rows, model, config, plan)
    assert sum(map(len, result["primary"].values())) == 4
    assert all(
        v["adjusted_level"] == 0.9875
        for contrast in result["primary"].values()
        for v in contrast.values()
    )
    bad = copy.deepcopy(rows)
    bad[0]["decisions"] = {}
    with pytest.raises(ValueError, match="pre-CE"):
        module.evaluate_policies(bad, model, config, plan)


def test_committed_plan_recomputes_from_frozen_train_groups():
    from temporalproof.training.nested_plan import NestedConfig, load_plan

    config = NestedConfig.model_validate_json(
        Path("configs/experiments/router_nested_cuda_v1.json").read_text()
    )
    plan = load_plan(config)
    assert len(plan["router_fit_ids"]) == 1650 and len(plan["outer_ids"]) == 408
    assert len(plan["train_ids"]) == 2058


@pytest.mark.parametrize("cross_encoder", [False, True])
def test_fixed_epoch_training_wrapper_uses_fit_labels_only_on_tiny_cpu_model(cross_encoder):
    torch = pytest.importorskip("torch")
    from temporalproof.evaluation.nested_fold import fit_model
    from temporalproof.retrieval.bm25 import Hit
    from temporalproof.training.contrastive import FinetuneConfig
    from temporalproof.training.listwise import RerankConfig

    class Forbidden:
        @property
        def gold_docs_final_global(self):
            pytest.fail("nonfit labels accessed")

    records = {
        q: SimpleNamespace(
            query_ko=f"query{q}",
            gold_docs_final_global=[q * 10],
            docs_ko=[SimpleNamespace(global_doc_id=q * 10 + i) for i in range(3)],
        )
        for q in (1, 2)
    }
    records[99] = Forbidden()
    texts = {d: "x" * (d % 10 + 1) + str(d) for d in (10, 11, 12, 20, 21, 22)}
    lexical = {q: [Hit(d, float(100 - d)) for d in texts] for q in (1, 2)}

    class Tiny:
        def __init__(self):
            self.model = torch.nn.Linear(2, 1) if cross_encoder else torch.nn.Linear(8, 8)

        def enable_gradient_checkpointing(self):
            pass

        def release_cache(self):
            pass

        def embed(self, texts, **kwargs):
            values = torch.eye(8)[[sum(map(ord, t)) % 8 for t in texts]]
            return torch.nn.functional.normalize(self.model(values), dim=1)

        def logits(self, queries, passages, **kwargs):
            values = torch.tensor(
                [[len(q), len(p)] for q, p in zip(queries, passages, strict=True)],
                dtype=torch.float32,
            )
            return self.model(values)[:, 0]

    config = (
        RerankConfig(max_epochs=2, batch_groups=2, sibling_negatives=1, rank_negatives=1)
        if cross_encoder
        else FinetuneConfig(max_epochs=3, batch_size=2, sibling_negatives=1, rank_negatives=1)
    )
    epochs = fit_model(
        Tiny(),
        records,
        [1, 2],
        lexical,
        texts,
        {d: str(d) for d in texts},
        config,
        cross_encoder=cross_encoder,
        note=lambda _: None,
    )
    assert len(epochs) == (2 if cross_encoder else 3)
    assert all(e["steps"] == 1 and np.isfinite(e["loss_mean"]) for e in epochs)


def test_nested_queue_freezes_router_before_outer_and_excludes_observed_partitions():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "nested_queue", "experiments/run_nested_router.py"
    )
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    jobs = queue.jobs()
    assert [j["name"] for j in jobs] == [
        "prepare",
        "inner0",
        "inner1",
        "inner2",
        "inner3",
        "router_fit",
        "outer",
        "evaluation",
        "export",
    ]
    assert len({j["output"] for j in jobs}) == 9
    assert all(
        not any(
            term in " ".join(j["command"])
            for term in ("transfer_t1", "final_test", "online_latency")
        )
        for j in jobs
    )


def test_nested_config_rejects_unknown_primary_budget():
    from temporalproof.training.nested_plan import NestedConfig

    data = json.loads(Path("configs/experiments/router_nested_cuda_v1.json").read_text())
    data["primary_budget"] = 0.33
    with pytest.raises(ValueError, match="budgets"):
        NestedConfig.model_validate(data)
