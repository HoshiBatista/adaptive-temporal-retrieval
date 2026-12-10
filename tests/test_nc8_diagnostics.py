import importlib.util
import math
from pathlib import Path

import pytest


def load(name, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    spec = importlib.util.spec_from_file_location(name, f"experiments/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_target_sign_reversals_and_ties(monkeypatch):
    module = load("nc8_saved_diagnostics", monkeypatch)
    r = module.sign_table([-1, 0, 1, 1e-14], [1, 0, -1, 0])
    assert r["sign_confusion"] == [[0, 0, 1], [0, 2, 0], [1, 0, 0]]
    assert r["opposite_nonzero"] == 2
    assert r["same_sign_fraction"] == 0.5
    with pytest.raises(ValueError):
        module.sign_table([1], [float("nan")])


def test_planning_counts_clusters_not_duplicate_rows(monkeypatch):
    module = load("nc8_saved_diagnostics", monkeypatch)
    one = module.planning([-0.1, 0.1], ["a", "b"])
    dup = module.planning([-0.1, -0.1, 0.1, 0.1], ["a", "a", "b", "b"])
    assert one["cluster_robust_se"] == pytest.approx(0.1)
    assert dup["cluster_robust_se"] == pytest.approx(one["cluster_robust_se"])
    assert dup["source_groups"] == 2
    assert one["required_groups_by_effect"] == dup["required_groups_by_effect"]
    assert one["mde_by_group_count"]["150"] / one["mde_by_group_count"]["300"] == pytest.approx(
        math.sqrt(2)
    )
    for effects, family in (([0], 2), ([0.01], 0)):
        with pytest.raises(ValueError):
            module.planning([0, 1], ["a", "b"], effects, family)


def test_size_subsets_preserve_groups_and_exclude_score_queries(monkeypatch):
    module = load("run_nc8_ce_size", monkeypatch)
    groups = [[0, 1], [2], [3, 4], [5]]
    fit = [0, 1, 2, 5]
    subsets = module.subsets(groups, fit, 1729, caps=(2, 3))
    assert subsets == module.subsets(groups, fit, 1729, caps=(2, 3))
    assert set(subsets["2"]) <= set(subsets["3"]) <= set(fit)
    for ids in subsets.values():
        assert not set(ids) & {3, 4}
        assert (0 in ids) == (1 in ids)
    with pytest.raises(ValueError, match="cuts group"):
        module.subsets(groups, [0, 2], 1729)
