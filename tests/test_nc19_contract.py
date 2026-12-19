import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path("experiments").resolve()))
from run_nc19_contract import factorial  # noqa: E402


def test_factorial_effects_separate_main_changes_from_interaction():
    result = factorial(
        {"known100": [1, 2], "unknown100": [3, 4], "known300": [4, 5], "unknown300": [10, 11]}
    )
    assert np.array_equal(result["unknown_minus_known_average"], [4, 4])
    assert np.array_equal(result["depth300_minus100_average"], [5, 5])
    assert np.array_equal(result["date_depth_interaction"], [4, 4])
    with pytest.raises(ValueError):
        factorial({"known100": [1], "unknown100": [2, 3], "known300": [1], "unknown300": [1]})
