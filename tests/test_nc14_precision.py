import importlib
from pathlib import Path

import pytest


def test_repeated_queries_in_same_groups_do_not_create_independent_precision(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    module = importlib.import_module("plan_nc14_precision")
    delta, groups = [0.1, -0.05, 0.02, -0.01], ["a", "b", "c", "d"]
    first = module.planning(delta, groups)
    repeated = module.planning(delta * 3, groups * 3)
    assert repeated["cluster_influence_standard_error"] == pytest.approx(
        first["cluster_influence_standard_error"]
    )
    assert first["ni_margin_sensitivity"] == repeated["ni_margin_sensitivity"]
    assert first["selected_ni_margin"] is None
    assert first["confirmatory_ni_executed"] is False
