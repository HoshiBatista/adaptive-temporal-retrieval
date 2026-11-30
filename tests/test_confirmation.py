from temporalproof.evaluation.confirmation import confirmation_ids


def test_confirmation_excludes_entire_fit_and_inspected_groups():
    groups = [[1, 2], [3], [4, 5], [6, 7], [8]]
    assert confirmation_ids(groups, [1], [5]) == [3, 6, 7, 8]


def test_confirmation_membership_is_order_independent_and_group_preserving():
    groups = [[3, 2], [7], [8, 9]]
    assert confirmation_ids(groups, [7], []) == [2, 3, 8, 9]
    assert confirmation_ids(list(reversed(groups)), [7], []) == [2, 3, 8, 9]
