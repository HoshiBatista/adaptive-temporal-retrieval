import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from temporalproof.data.splits import SplitManifest
from temporalproof.evaluation.frozen_validation import verify_fit_ids
from temporalproof.retrieval.frozen_pair import frozen_pair_scores


def test_saved_scores_match_independent_sklearn_transform_and_inference():
    x = np.random.default_rng(42).normal(size=(40, 6))
    y = np.arange(40) % 2
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1, class_weight="balanced").fit(scaler.transform(x), y)
    state = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": model.coef_.tolist(),
        "intercept": model.intercept_.tolist(),
    }
    actual = frozen_pair_scores(x, state)
    assert np.allclose(actual, model.decision_function(scaler.transform(x)), atol=1e-12)


@pytest.mark.parametrize("invalid", ["zero_scale", "wrong_width", "nan"])
def test_invalid_saved_scorer_contract_fails(invalid):
    state = {"mean": [0, 0], "scale": [1, 1], "coef": [[1, 2]], "intercept": [0]}
    x = np.ones((3, 2))
    if invalid == "zero_scale":
        state["scale"] = [0, 1]
    elif invalid == "wrong_width":
        x = np.ones((3, 3))
    else:
        x[0, 0] = float("nan")
    with pytest.raises(ValueError):
        frozen_pair_scores(x, state)


def test_fit_ids_cannot_include_validation_queries():
    split = SplitManifest(
        dataset_sha256="a" * 64,
        seed=1729,
        audit={},
        groups={"train": [[q] for q in range(500)], "validation": [[500]], "test": [[501]]},
    )
    with pytest.raises(ValueError):
        verify_fit_ids(split, list(range(1, 501)))
