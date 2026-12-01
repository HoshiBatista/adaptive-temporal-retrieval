import pytest

from temporalproof.evaluation.fc_power import planning, power


def test_planning_rescales_standard_error_by_group_count():
    z = 1.959963984540054
    plan = planning([-z * 0.01, z * 0.01], groups=400, test_groups=100)
    assert plan["se_dev"] == pytest.approx(0.01)
    assert plan["se_test"] == pytest.approx(0.02)
    assert plan["z_bonferroni"] == pytest.approx(2.394, abs=1e-3)
    assert plan["mde_80"] == pytest.approx((2.394 + 0.8416) * 0.02, abs=1e-3)


def test_power_is_80_percent_at_the_minimum_detectable_effect():
    plan = planning([-0.02, 0.02], groups=435)
    assert power(plan["mde_80"], plan["se_test"], plan["z_bonferroni"]) == pytest.approx(0.8)
    assert power(0.0, plan["se_test"], plan["z_bonferroni"]) < 0.01
