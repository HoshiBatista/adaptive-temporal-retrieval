from datetime import date, datetime

from temporalproof.evaluation.pair_logistic import temporal_pair_features


def test_unknown_and_known_nonmatching_dates_remain_distinguishable():
    target = date(2033, 4, 5)
    assert temporal_pair_features(None, datetime(2033, 4, 5)) == [0, 0]
    assert temporal_pair_features(target, None) == [0, 0]
    assert temporal_pair_features(target, datetime(2032, 4, 5)) == [1, 0]
    assert temporal_pair_features(target, datetime(2033, 4, 5)) == [1, 1]


def test_start_match_uses_calendar_day_without_deriving_interval():
    target = date(2033, 4, 5)
    assert temporal_pair_features(target, datetime(2033, 4, 5, 12)) == [1, 1]
    assert temporal_pair_features(target, datetime(2033, 4, 4)) == [1, 0]
