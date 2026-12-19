import sys
from pathlib import Path

sys.path.insert(0, str(Path("experiments").resolve()))
from analyze_nc17_precision import required_groups  # noqa: E402


def test_observed_loss_cannot_be_powered_away_when_it_exceeds_the_margin():
    assert required_groups(0.08, 0.005, -0.009) is None
    assert required_groups(0.08, 0.009, -0.009) is None
    assert required_groups(0.08, 0.01, -0.009) > required_groups(0.08, 0.01, 0)
    assert required_groups(0.08, 0.02, -0.009) < required_groups(0.08, 0.01, -0.009)
