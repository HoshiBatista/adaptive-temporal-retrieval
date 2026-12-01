from datetime import date

import pytest

from temporalproof.temporal.validity import (
    Interval,
    Revision,
    Status,
    affects,
    current_key,
    intervals,
    status_at,
)

D = date


def test_implicit_end_is_next_known_start_and_both_endpoints_follow_half_open_rule():
    revs = [Revision(1, D(2021, 1, 1)), Revision(2, D(2022, 6, 1)), Revision(3, D(2023, 1, 1))]
    first, second, third = intervals(revs)
    assert (first.end, second.end, third.end) == (D(2022, 6, 1), D(2023, 1, 1), None)
    assert status_at(first, D(2022, 5, 31)) is Status.VALID
    assert status_at(first, D(2022, 6, 1)) is Status.EXPIRED  # end is exclusive
    assert status_at(second, D(2022, 6, 1)) is Status.VALID  # start is inclusive
    assert status_at(third, D(2020, 1, 1)) is Status.NOT_YET_VALID
    assert status_at(third, D(2099, 1, 1)) is Status.VALID


def test_order_of_input_does_not_matter_and_explicit_end_wins():
    revs = [Revision(2, D(2022, 1, 1)), Revision(1, D(2020, 1, 1), D(2020, 12, 31))]
    by_key = {i.key: i for i in intervals(revs)}
    assert by_key[1].end == D(2020, 12, 31)
    assert status_at(by_key[1], D(2021, 6, 1)) is Status.EXPIRED
    assert current_key(revs, D(2021, 6, 1)) is None  # gap: nothing in force
    assert current_key(revs, D(2022, 6, 1)) == 2


def test_unknown_start_is_unknown_not_current():
    revs = [Revision(1, D(2021, 1, 1)), Revision(2, None)]
    unknown = intervals(revs)[1]
    assert status_at(unknown, D(2030, 1, 1)) is Status.UNKNOWN
    assert intervals(revs)[0].end is None  # an undated revision ends nothing
    assert status_at(Interval(9, None, None), D(2000, 1, 1)) is Status.UNKNOWN


def test_invalid_intervals_are_rejected():
    with pytest.raises(ValueError, match="same day"):
        intervals([Revision(1, D(2021, 1, 1)), Revision(2, D(2021, 1, 1))])
    with pytest.raises(ValueError, match="after"):
        intervals([Revision(1, D(2021, 1, 1), D(2021, 1, 1))])


def test_historical_questions_stay_historical():
    assert affects(D(2023, 1, 1), None)  # present-day question
    assert affects(D(2099, 1, 1), None)  # future revision still flags the current answer
    assert not affects(D(2023, 1, 1), D(2022, 6, 1))  # asked about mid-2022
    assert affects(D(2023, 1, 1), D(2023, 1, 1))  # boundary day is affected
    assert affects(None, D(2000, 1, 1))  # unknown start: conservative
