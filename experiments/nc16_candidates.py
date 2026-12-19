"""Equal-size lexical/dense candidate allocation, without labels or CE outcomes."""


def balanced_pool(sparse, dense, baseline, *, size=100, protected=10, offset=60):
    if not 0 <= protected < size or offset < 1:
        raise ValueError("invalid pool dimensions")
    for ranking in (sparse, dense, baseline):
        if len(ranking) < size or len(ranking) != len(set(ranking)):
            raise ValueError("unique component rankings must cover the pool budget")
    if not set(baseline[:protected]) <= set(sparse) | set(dense):
        raise ValueError("baseline prefix is outside the component union")
    selected, seen = list(baseline[:protected]), set(baseline[:protected])
    positions = [0, 0]
    rankings = (sparse, dense)
    while len(selected) < size:
        changed = False
        for i, ranking in enumerate(rankings):
            while positions[i] < len(ranking) and ranking[positions[i]] in seen:
                positions[i] += 1
            if positions[i] < len(ranking):
                d = ranking[positions[i]]
                selected.append(d)
                seen.add(d)
                positions[i] += 1
                changed = True
            if len(selected) == size:
                break
        if not changed:
            raise ValueError("component union cannot fill candidate budget")
    scores = {}
    for ranking in rankings:
        for rank, d in enumerate(ranking, 1):
            scores[d] = scores.get(d, 0) + 1 / (offset + rank)
    return selected[:protected] + sorted(selected[protected:], key=lambda d: (-scores[d], d))
