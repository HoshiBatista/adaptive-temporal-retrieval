import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path("experiments").resolve()))
from complete_nc27_analysis import canonical_groups  # noqa: E402


def test_aggregation_uses_canonical_groups_and_rejects_leakage():
    split = SimpleNamespace(groups={"train": [[1, 2], [3, 4]]})
    plan = {"fit_ids": [1], "score_ids": [3, 4], "group_of": {"1": "1", "3": "3", "4": "3"}}
    assert canonical_groups(plan, split) == ["3", "3"]
    with pytest.raises(ValueError, match="noncanonical"):
        canonical_groups(plan | {"group_of": {"1": "1", "3": "3", "4": "4"}}, split)
    with pytest.raises(ValueError, match="overlap"):
        canonical_groups(
            {"fit_ids": [1], "score_ids": [2], "group_of": {"1": "1", "2": "1"}}, split
        )
