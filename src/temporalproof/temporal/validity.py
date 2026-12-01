"""Validity intervals of document revisions and their status at a point in time.

Convention: a revision is in force on the half-open interval `[valid_from, valid_until)`.
When `valid_until` is not stated it is the `valid_from` of the next revision with a known
start, or open-ended for the latest one. A revision without a known `valid_from` has
**unknown** applicability: it is never treated as current or as superseded by default.
Publication or ingestion time is kept separately and never substitutes for validity.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum


class Status(StrEnum):
    VALID = "valid"
    NOT_YET_VALID = "not_yet_valid"
    EXPIRED = "expired"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Revision:
    key: int
    valid_from: date | None
    valid_until: date | None = None  # explicit end, if the source states one


@dataclass(frozen=True)
class Interval:
    key: int
    start: date | None
    end: date | None  # exclusive; None = open-ended (or unknown when start is None)


def intervals(revisions: Sequence[Revision]) -> list[Interval]:
    """Effective intervals in input order; implicit ends come from the next known start."""
    starts = sorted((r.valid_from, r.key) for r in revisions if r.valid_from is not None)
    for (a, _), (b, _) in zip(starts, starts[1:], strict=False):
        if a == b:
            raise ValueError(f"two revisions take effect on the same day: {a}")
    next_start = {key: starts[i + 1][0] for i, (_, key) in enumerate(starts[:-1])}
    out = []
    for r in revisions:
        if r.valid_from is not None and r.valid_until is not None and r.valid_until <= r.valid_from:
            raise ValueError(f"revision {r.key}: valid_until must be after valid_from")
        end = r.valid_until if r.valid_until is not None else next_start.get(r.key)
        out.append(
            Interval(r.key, r.valid_from, end if r.valid_from is not None else r.valid_until)
        )
    return out


def status_at(interval: Interval, as_of: date) -> Status:
    if interval.start is None:
        return Status.UNKNOWN
    if as_of < interval.start:
        return Status.NOT_YET_VALID
    if interval.end is not None and as_of >= interval.end:
        return Status.EXPIRED
    return Status.VALID


def current_key(revisions: Sequence[Revision], today: date) -> int | None:
    """The revision in force on `today`, or None if no dated revision applies."""
    for interval in intervals(revisions):
        if status_at(interval, today) is Status.VALID:
            return interval.key
    return None


def affects(revision_start: date | None, as_of: date | None) -> bool:
    """Whether a new revision can change the evidence for a question asked `as_of`.

    A question without `as_of` is about "the current rule" and is always affected, even by a
    revision that takes effect later: nothing re-checks it on that day. A new revision with
    an unknown start conservatively affects every question. A historical question dated
    before the new revision takes effect stays historical and is not affected.
    """
    if revision_start is None or as_of is None:
        return True
    return as_of >= revision_start
