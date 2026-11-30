from temporalproof.evaluation.pair_audit import fold_map, weak_candidates


def test_weak_sampler_excludes_own_positive_aliases_and_duplicate_text():
    texts = {1: "Rule A", 2: "rule  a", 3: "Rule B", 4: "rule b", 5: "Rule C"}
    assert weak_candidates([2, 1, 3, 4, 5], {1}, texts) == [3, 5]


def test_weak_sampler_ignores_unvisited_labels_and_folds_protect_groups():
    groups = {q: str(q // 2) for q in range(20)}
    mapping = fold_map(list(groups), groups)
    assert mapping == fold_map(list(reversed(groups)), groups)
    assert set(mapping.values()) == set(range(5))
    assert all(mapping[q] == mapping[q + 1] for q in range(0, 20, 2))
    assert weak_candidates([2, 3], {1}, {1: "positive", 2: "unjudged", 3: "other"}, 1) == [2]


def test_pair_features_use_pair_similarity_and_fast_retrieval_signals():
    from temporalproof.evaluation.pair_logistic import grams, pair_features

    assert grams("휴직 신청") == grams("휴직신청")
    features = pair_features({"a"}, {"abc"}, {"a"}, {"abc"}, 2, 0.02)
    assert features == [1.0, 1.0, 0.5, 0.02]
