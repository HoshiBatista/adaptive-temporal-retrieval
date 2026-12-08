from itertools import product

import numpy as np
import pytest

from temporalproof.evaluation.budget_pilot import budget_oracle, prefix_fusion
from temporalproof.evaluation.var_components import component_rankings


def test_full_budget_matches_existing_global_formula_and_retains_tail():
    ranking = list(range(120))
    logits = {d: float((d * 13) % 17) for d in ranking[:100]}
    expected = component_rankings(
        ranking[:100], [0] * 100, logits, alpha=0.25, touch_top=10, min_size=2
    )
    assert prefix_fusion(ranking, logits, 100) == expected["global_fused"] + ranking[100:]
    for k in (0, 10, 25, 50, 100):
        out = prefix_fusion(ranking, logits, k)
        assert set(out) == set(ranking)
        assert out[k:] == ranking[k:]
        if k == 10:
            assert set(out[:10]) == set(ranking[:10])


def test_tied_logits_keep_fast_order():
    ranking = list(range(100))
    assert prefix_fusion(ranking, {d: 1.0 for d in ranking}, 100) == ranking


@pytest.mark.parametrize("bad", ["nan", "missing", "budget", "duplicates"])
def test_bad_cached_evidence_is_rejected(bad):
    ranking = list(range(100))
    logits = {d: float(d) for d in ranking}
    k = 25
    if bad == "nan":
        logits[0] = float("nan")
    elif bad == "missing":
        logits.pop(0)
    elif bad == "budget":
        k = 30
    else:
        ranking[1] = ranking[0]
    with pytest.raises(ValueError):
        prefix_fusion(ranking, logits, k)


@pytest.mark.parametrize("cap", [0, 1, 2, 3, 6])
def test_gold_budget_bound_matches_exhaustive_assignments(cap):
    quality = np.array([[0.4, 0.8, 0.2], [0.6, 0.5, 1.0], [0.1, 0.4, 0.7]])
    costs = (0, 2, 6)
    candidates = [
        sum(quality[i, j] for i, j in enumerate(choice)) / 3
        for choice in product(range(3), repeat=3)
        if sum(costs[j] for j in choice) <= int(cap * 3)
    ]
    assert budget_oracle(quality, costs, cap) == pytest.approx(max(candidates))
