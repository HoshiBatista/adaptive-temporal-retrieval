import importlib.util

import pytest

SPEC = importlib.util.spec_from_file_location(
    "nc14_errors", "experiments/analyze_nc14_external_errors.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_missing_head_and_missing_pool_are_different_bottlenecks():
    outside = module.diagnose([0, 1, 2, 3], [1, 0, 2, 3], {3}, head=2)
    assert outside["no_positive_head"] and not outside["no_positive_pool"]
    assert outside["ideal_head_ndcg_at_10"] == 0
    absent = module.diagnose([0, 1, 2], [1, 0, 2], {7}, head=2)
    assert absent["no_positive_head"] and absent["no_positive_pool"]
    assert absent["delta"] == 0


def test_ideal_head_is_normalized_by_all_original_judgments():
    detail = module.diagnose(list(range(20)), list(range(20)), {0, 1, 19}, head=2)
    assert 0 < detail["ideal_head_ndcg_at_10"] < 1
    harm = module.diagnose(list(range(20)), list(reversed(range(20))), {0})
    assert harm["delta"] < 0 and harm["top10_positive_lost"]
    assert harm["recall100_delta"] == 0
    with pytest.raises(ValueError):
        module.diagnose([0, 0], [0, 1], {0})
