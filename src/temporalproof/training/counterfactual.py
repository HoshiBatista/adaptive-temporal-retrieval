"""Date/duration counterfactuals: near-identical passages that are wrong in time.

A variant changes one or two number+unit expressions of a passage (years, months, days,
month-durations, hours, weeks, percentages). It keeps everything else verbatim, so it can
only be told apart from the original by its temporal or quantitative content. Variants are
deterministic given a seed, and variants equal to any provided real text are dropped.
"""

import hashlib
import re
from collections.abc import Iterable

from temporalproof.data.splits import normalize

# Order matters: "개월" must be matched before "월".
PATTERN = re.compile(r"(?<!\d)(\d{1,4})(\s*)(개월|년|월|일|주|시간|%)")


def _rng(seed: str):
    state = int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "big")
    while True:
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        yield state >> 33


def _replacement(value: int, unit: str, draw: int) -> int:
    if unit == "년" and value >= 1000:
        return value + (-1, 1, -2, 2, -3, 3)[draw % 6]
    if unit == "월":
        return (value - 1 + 1 + draw % 11) % 12 + 1  # any other month
    if unit == "일" and 1 <= value <= 31:
        return (value - 1 + 1 + draw % 27) % 28 + 1  # another day 1..28
    if unit == "%":
        return max(1, value + (-10, 10, -5, 5)[draw % 4])
    return max(1, value + (-1, 1, -2, 2, 3)[draw % 5]) if value > 1 else value + 1 + draw % 3


def counterfactuals(text: str, count: int, seed: str, forbidden: Iterable[str] = ()) -> list[str]:
    """Up to `count` distinct variants, none equal (normalized) to the text or `forbidden`."""
    matches = list(PATTERN.finditer(text))
    if not matches or count < 1:
        return []
    banned = {normalize(text)} | {normalize(t) for t in forbidden}
    variants: list[str] = []
    draws = _rng(seed)
    for _ in range(count * 6):
        if len(variants) == count:
            break
        chosen = sorted({next(draws) % len(matches) for _ in range(1 + next(draws) % 2)})
        pieces, cursor = [], 0
        for index in chosen:
            match = matches[index]
            value, gap, unit = int(match.group(1)), match.group(2), match.group(3)
            new = _replacement(value, unit, next(draws))
            if new == value:
                continue
            pieces.append(text[cursor : match.start()])
            pieces.append(f"{new}{gap}{unit}")
            cursor = match.end()
        candidate = "".join(pieces) + text[cursor:]
        key = normalize(candidate)
        if key not in banned:
            banned.add(key)
            variants.append(candidate)
    return variants
