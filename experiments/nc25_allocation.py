"""Exact-cost batch allocation from pre-CE utility predictions."""

import numpy as np

DEPTHS = np.array([0, 10, 25, 50, 100])


def allocate(utilities, budget):
    values = np.asarray(utilities, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(DEPTHS) or not np.isfinite(values).all():
        raise ValueError("finite query-by-depth utilities required")
    if not isinstance(budget, int) or budget < 0 or budget % 5:
        raise ValueError("nonnegative budget in multiples of five required")
    units = budget // 5
    dp = np.full(units + 1, -np.inf)
    dp[0] = 0
    back = np.full((len(values), units + 1), -1, dtype=np.int8)
    for i, row in enumerate(values):
        nxt = np.full_like(dp, -np.inf)
        for j, depth in enumerate(DEPTHS // 5):
            if depth > units:
                continue
            candidate = dp[: units + 1 - depth] + row[j]
            improve = candidate > nxt[depth:]
            nxt[depth:][improve] = candidate[improve]
            back[i, depth:][improve] = j
        dp = nxt
    if not np.isfinite(dp[units]):
        raise ValueError("unreachable exact budget")
    choice = []
    for i in reversed(range(len(values))):
        j = int(back[i, units])
        choice.append(j)
        units -= int(DEPTHS[j] // 5)
    return np.array(choice[::-1])
