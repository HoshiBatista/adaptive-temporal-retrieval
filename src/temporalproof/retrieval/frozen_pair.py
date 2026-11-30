"""Inference for saved scaled linear pair scorers."""

import numpy as np


def frozen_pair_scores(features: np.ndarray, state: dict) -> np.ndarray:
    matrix = np.asarray(features, dtype=float)
    mean = np.asarray(state["mean"], dtype=float)
    scale = np.asarray(state["scale"], dtype=float)
    coef = np.asarray(state["coef"], dtype=float)
    intercept = np.asarray(state["intercept"], dtype=float)
    if (
        matrix.ndim != 2
        or mean.ndim != 1
        or scale.shape != mean.shape
        or coef.shape != (1, len(mean))
        or intercept.shape != (1,)
        or matrix.shape[1] != len(mean)
        or (scale <= 0).any()
        or not all(np.isfinite(v).all() for v in (matrix, mean, scale, coef, intercept))
    ):
        raise ValueError("invalid frozen linear model dimensions or values")
    return ((matrix - mean) / scale) @ coef[0] + intercept[0]
