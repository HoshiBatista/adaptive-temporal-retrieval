import numpy as np
import pytest

from temporalproof.evaluation.pair_logistic import temporal_columns


def test_availability_arm_discards_match_but_keeps_known_nonmatch_available():
    values = np.array([[0, 0], [1, 0], [1, 1]])
    selected = temporal_columns(values, availability_only=True)
    assert selected.tolist() == [[0], [1], [1]]
    assert temporal_columns(values).tolist() == values.tolist()
    changed = values.copy()
    changed[:, 1] = 0
    assert np.array_equal(selected, temporal_columns(changed, availability_only=True))


def test_temporal_column_contract_rejects_incorrect_input_shape():
    with pytest.raises(ValueError):
        temporal_columns(np.zeros((100, 1)), availability_only=True)
