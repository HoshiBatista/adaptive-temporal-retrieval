"""Role-isolated VCE negative policies on identical training-positive support.

Calendar/duration edits are weak synthetic negatives, not new relevance judgments.
The legacy counterfactual generator is deliberately unchanged.
"""

import hashlib
import re
from collections.abc import Mapping, Sequence, Set
from datetime import date

from temporalproof.data.splits import normalize
from temporalproof.evaluation.error_decomposition import char_trigrams
from temporalproof.retrieval.version_families import families_from_pairs, pair_similarities
from temporalproof.training.contrastive import Example

CALENDAR = (
    re.compile(
        r"(?<!\d)(?P<year>(?:19|20)\d{2})\s*년(?:\s*(?P<month>\d{1,2})\s*월(?:\s*(?P<day>\d{1,2})\s*일)?)?"
    ),
    re.compile(r"(?<!\d)(?P<year>(?:19|20)\d{2})-(?P<month>\d{2})-(?P<day>\d{2})(?!\d)"),
)
YEARLESS_DAY = re.compile(r"(?<!\d)\d{1,2}\s*월\s*\d{1,2}\s*일")
DURATION = re.compile(
    r"(?<!\d)(?P<value>\d{1,3})(?P<gap>\s*)(?P<unit>개월|시간|주|년|일(?:간|\s*동안))"
)
POLICIES = ("real_only", "date_only", "duration_only", "mixed")


def isolated_variants(
    text: str, kind: str, count: int, seed: str, forbidden_keys: Set[str] = frozenset()
) -> list[str]:
    """Change exactly one calendar component or explicit duration; never infer a date."""
    if kind not in {"date", "duration"} or count < 0:
        raise ValueError("unsupported counterfactual role/count")
    occupied = []
    edits = []
    for pattern in CALENDAR:
        for match in pattern.finditer(text):
            if any(match.start() < b and a < match.end() for a, b in occupied):
                continue
            occupied.append(match.span())  # invalid calendar spans cannot become durations
            fields = {k: int(v) for k, v in match.groupdict().items() if v is not None}
            try:
                date(fields["year"], fields.get("month", 1), fields.get("day", 1))
            except ValueError:
                continue
            if kind == "date":
                for field, value in fields.items():
                    for delta in (-3, -2, -1, 1, 2, 3):
                        changed = {**fields, field: value + delta}
                        try:
                            date(changed["year"], changed.get("month", 1), changed.get("day", 1))
                        except ValueError:
                            continue
                        left, right = match.span(field)
                        edits.append((left, right, str(changed[field]).zfill(right - left)))
    if kind == "duration":
        occupied.extend(m.span() for m in YEARLESS_DAY.finditer(text))
        for match in DURATION.finditer(text):
            if any(match.start() < b and a < match.end() for a, b in occupied):
                continue
            value = int(match["value"])
            for delta in (-3, -2, -1, 1, 2, 3):
                if value + delta > 0:
                    left, right = match.span("value")
                    edits.append((left, right, str(value + delta)))
    original_key = normalize(text)
    candidates = {}
    for left, right, replacement in edits:
        candidate = text[:left] + replacement + text[right:]
        key = normalize(candidate)
        if key != original_key and key not in forbidden_keys:
            candidates.setdefault(key, candidate)
    return sorted(
        candidates.values(), key=lambda s: (hashlib.sha256((seed + s).encode()).digest(), s)
    )[:count]


def matched_groups(
    query_id: int,
    query: str,
    pool: Sequence[int],
    relevant: Set[int],
    texts: Mapping[int, str],
    *,
    seed: int,
    tau: float,
    forbidden_keys: Set[str],
    synthetic: dict[int, str],
):
    """Three negatives per group; retain a positive only if all four policies exist."""
    labels = families_from_pairs(
        len(pool), pair_similarities([char_trigrams(texts[d]) for d in pool]), tau
    )
    family = dict(zip(pool, labels, strict=True))
    aliases = {normalize(texts[d]) for d in relevant}
    arms = {p: [] for p in POLICIES}
    for positive in sorted(set(pool) & relevant):
        siblings, seen = [], set()
        for doc_id in pool:
            key = normalize(texts[doc_id])
            if (
                doc_id not in relevant
                and family[doc_id] == family[positive]
                and key not in aliases | seen
            ):
                siblings.append(doc_id)
                seen.add(key)
        if len(siblings) < 3:
            continue
        date_variants = isolated_variants(
            texts[positive], "date", 3, f"{seed}:{query_id}:{positive}:date", forbidden_keys
        )
        duration_variants = isolated_variants(
            texts[positive], "duration", 3, f"{seed}:{query_id}:{positive}:duration", forbidden_keys
        )
        if min(len(date_variants), len(duration_variants)) < 3:
            continue
        ids = []
        for text in date_variants + duration_variants:
            new_id = -(len(synthetic) + 1)
            if new_id in texts or new_id in synthetic:
                raise ValueError("synthetic ID collision")
            synthetic[new_id] = text
            ids.append(new_id)
        negatives = {
            "real_only": siblings[:3],
            "date_only": ids[:3],
            "duration_only": ids[3:],
            "mixed": [siblings[0], ids[0], ids[3]],
        }
        for policy, values in negatives.items():
            arms[policy].append(Example(query_id, query, positive, tuple(values)))
    return arms
