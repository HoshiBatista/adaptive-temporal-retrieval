import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path("experiments").resolve()))
from nc25_allocation import DEPTHS, allocate  # noqa: E402


def test_exact_budget_optimizer_matches_exhaustive_search():
    values = np.random.default_rng(42).normal(size=(4, 5))
    choice = allocate(values, 100)
    feasible = [c for c in itertools.product(range(5), repeat=4) if DEPTHS[list(c)].sum() == 100]
    assert DEPTHS[choice].sum() == 100
    assert values[np.arange(4), choice].sum() == pytest.approx(
        max(values[np.arange(4), c].sum() for c in feasible)
    )
    assert np.array_equal(choice, allocate(values, 100))
    with pytest.raises(ValueError, match="unreachable"):
        allocate(np.zeros((1, 5)), 5)
