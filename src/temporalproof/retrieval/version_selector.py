"""V3 selector features: which version inside a near-duplicate family fits the query?

The central signal is **version-distinguishing overlap**: tokens a version has that not every
family member shares, intersected with the query's tokens. Revisions of one policy differ
mostly in dates, durations and numbers, so these tokens decide applicability. Date
relations to the query anchor complement them. No fine-tuned encoder score is used.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from temporalproof.retrieval.document_time import analyze_document_time
from temporalproof.retrieval.query_time import analyze_query_time

FEATURE_NAMES = (
    "distinct_overlap",
    "distinct_overlap_fraction",
    "query_distinct_coverage",
    "numeric_distinct_overlap",
    "shared_explicit_dates",
    "start_known",
    "start_on_or_before_anchor",
    "start_after_anchor",
    "latest_start_on_or_before_anchor",
    "log_days_to_anchor",
    "lexical_z_in_family",
    "first_stage_rank_in_family",
    "log_family_size",
)


@dataclass(frozen=True)
class TextInfo:
    tokens: frozenset[str]
    dates: frozenset[tuple[str, datetime]]
    start: datetime | None


def explicit_date_set(text: str) -> frozenset[tuple[str, datetime]]:
    return frozenset(
        (m.precision, m.lower)
        for m in analyze_query_time(text).mentions
        if m.status == "explicit" and m.lower is not None
    )


def text_info(text: str, tokenize: Callable[[str], list[str]], *, passage: bool) -> TextInfo:
    return TextInfo(
        tokens=frozenset(tokenize(text)),
        dates=explicit_date_set(text),
        start=analyze_document_time(text).start if passage else None,
    )


def query_anchor(query: TextInfo) -> datetime | None:
    """Latest explicit calendar lower bound in the query (any role), as in V3-D."""
    return max((d for _, d in query.dates), default=None)


def _has_digit(token: str) -> bool:
    return any(c.isdigit() for c in token)


def family_features(
    query: TextInfo,
    members: Sequence[TextInfo],
    lexical_scores: Sequence[float],
    first_stage_ranks: Sequence[int],
) -> list[dict[str, float]]:
    """One feature row per family member; members must be listed in a consistent order."""
    if not members or not len(members) == len(lexical_scores) == len(first_stage_ranks):
        raise ValueError("aligned, nonempty family inputs are required")
    shared = frozenset.intersection(*(m.tokens for m in members))
    distinct = [m.tokens - shared for m in members]
    query_distinct = query.tokens & frozenset().union(*distinct)
    anchor = query_anchor(query)
    eligible = [i for i, m in enumerate(members) if anchor and m.start and m.start <= anchor]
    latest = max(eligible, key=lambda i: members[i].start, default=None)
    scores = np.asarray(lexical_scores, dtype=np.float64)
    spread = scores.std()
    order = {
        i: r for r, i in enumerate(sorted(range(len(members)), key=lambda i: first_stage_ranks[i]))
    }
    rows = []
    for i, member in enumerate(members):
        overlap = distinct[i] & query.tokens
        start = member.start
        rows.append(
            {
                "distinct_overlap": float(len(overlap)),
                "distinct_overlap_fraction": len(overlap) / max(1, len(distinct[i])),
                "query_distinct_coverage": len(overlap) / max(1, len(query_distinct)),
                "numeric_distinct_overlap": float(sum(_has_digit(t) for t in overlap)),
                "shared_explicit_dates": float(len(query.dates & member.dates)),
                "start_known": float(start is not None),
                "start_on_or_before_anchor": float(bool(anchor and start and start <= anchor)),
                "start_after_anchor": float(bool(anchor and start and start > anchor)),
                "latest_start_on_or_before_anchor": float(i == latest),
                "log_days_to_anchor": (
                    math.log1p(abs((start - anchor).days)) if anchor and start else 0.0
                ),
                "lexical_z_in_family": (
                    float((scores[i] - scores.mean()) / spread) if spread > 0 else 0.0
                ),
                "first_stage_rank_in_family": order[i] / max(1, len(members) - 1),
                "log_family_size": math.log(len(members)),
            }
        )
    return rows


def feature_matrix(rows: Sequence[dict[str, float]]) -> np.ndarray:
    return np.array([[row[name] for name in FEATURE_NAMES] for row in rows], dtype=np.float64)
