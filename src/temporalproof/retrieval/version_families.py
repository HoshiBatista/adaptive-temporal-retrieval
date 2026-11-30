"""V3: label-free version families among candidates and within-family reordering.

A family is a connected component of the graph whose edges join candidates with
character-trigram Jaccard >= tau. Reordering never moves a family: its members are
permuted only among the rank positions that family already occupies, so inter-family
order from the fast path is preserved.
"""

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime

from temporalproof.evaluation.error_decomposition import jaccard


def pair_similarities(grams: Sequence[frozenset[str]]) -> list[tuple[int, int, float]]:
    """All pairwise Jaccard similarities, computed once and reusable across thresholds."""
    return [
        (i, j, jaccard(grams[i], grams[j]))
        for i in range(len(grams))
        for j in range(i + 1, len(grams))
    ]


def families_from_pairs(
    size: int, pairs: Sequence[tuple[int, int, float]], tau: float
) -> list[int]:
    """Family label per candidate (union-find over pairs with similarity >= tau)."""
    if not 0 < tau <= 1:
        raise ValueError("tau must lie in (0, 1]")
    parent = list(range(size))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, similarity in pairs:
        if similarity >= tau:
            a, b = root(i), root(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return [root(i) for i in range(size)]


def families(grams: Sequence[frozenset[str]], tau: float) -> list[int]:
    return families_from_pairs(len(grams), pair_similarities(grams), tau)


def reorder_within_families(
    ranking: Sequence[int], labels: Sequence[int], key: Callable[[int], tuple]
) -> list[int]:
    """Sort each family's members by `key` inside that family's own rank positions."""
    if len(ranking) != len(labels):
        raise ValueError("one family label per candidate is required")
    positions: dict[int, list[int]] = {}
    for position, label in enumerate(labels):
        positions.setdefault(label, []).append(position)
    output = list(ranking)
    for slots in positions.values():
        members = sorted((ranking[p] for p in slots), key=key)
        for slot, doc_id in zip(slots, members, strict=True):
            output[slot] = doc_id
    return output


def oracle_key(relevant: set[int], fast_rank: Mapping[int, int]) -> Callable[[int], tuple]:
    """Upper bound: relevant versions first, ties by fast rank (diagnostic only)."""
    return lambda d: (d not in relevant, fast_rank[d])


def as_of_key(
    anchor: datetime | None,
    starts: Mapping[int, datetime | None],
    fast_rank: Mapping[int, int],
) -> Callable[[int], tuple]:
    """Latest version effective on or before the anchor first, then unknown, then later.

    Without an anchor every member keeps its fast-path order.
    """

    def key(d: int) -> tuple:
        start = starts.get(d)
        if anchor is None:
            return (0, 0.0, fast_rank[d])
        if start is None:
            return (1, 0.0, fast_rank[d])
        if start <= anchor:
            return (0, -start.timestamp(), fast_rank[d])
        return (2, start.timestamp(), fast_rank[d])

    return key
