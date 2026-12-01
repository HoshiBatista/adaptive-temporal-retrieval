import math

import pytest

from temporalproof.evaluation.var_meta import (
    binomial_two_sided_p,
    normal_two_sided_p,
    pool,
    se_from_interval,
)


def test_se_from_symmetric_interval():
    assert se_from_interval([-1.959963984540054, 1.959963984540054]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        se_from_interval([1.0, 1.0])


def test_homogeneous_estimates_give_equal_fixed_and_random_effects():
    result = pool([0.2, 0.2, 0.2], [0.1, 0.1, 0.1])
    assert result["fixed_effect"]["delta"] == pytest.approx(0.2)
    assert result["fixed_effect"]["se"] == pytest.approx(0.1 / math.sqrt(3))
    assert result["tau_squared"] == 0 and result["i_squared"] == 0
    assert result["random_effects"]["delta"] == pytest.approx(0.2)


def test_heterogeneity_widens_the_random_effects_interval():
    result = pool([0.0, 1.0, 2.0], [0.1, 0.1, 0.1])
    assert result["tau_squared"] > 0 and result["i_squared"] > 0.9
    assert result["random_effects"]["se"] > result["fixed_effect"]["se"]


def test_sign_and_normal_p_values():
    assert binomial_two_sided_p(5, 10) == pytest.approx(1.0)
    assert binomial_two_sided_p(10, 10) == pytest.approx(2 / 1024)
    assert normal_two_sided_p(1.959963984540054) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        pool([0.1], [0.1])
