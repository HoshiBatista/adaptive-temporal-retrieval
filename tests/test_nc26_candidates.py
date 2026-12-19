import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path("experiments").resolve()))
from run_nc26_candidates import selected_fusion  # noqa: E402

from temporalproof.evaluation.selective_latency import selective_fusion  # noqa: E402


def test_selected_fusion_preserves_unscored_positions_and_prefix_parity():
    fast = list(range(100))
    selected = list(range(0, 100, 4))
    logits = {d: float(d) for d in selected}
    result = selected_fusion(fast, selected, logits)
    assert sorted(result) == fast
    assert all(result[i] == d for i, d in enumerate(fast) if d not in selected)
    prefix = fast[:25]
    scores = {d: float(d) for d in prefix}
    assert selected_fusion(fast, prefix, scores) == selective_fusion(fast, scores, 25)
    with pytest.raises(ValueError, match="only selected"):
        selected_fusion(fast, selected, logits | {1: 5.0})
