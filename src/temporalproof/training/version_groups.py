"""Version-only listwise groups: a positive, its real family siblings and date counterfactuals.

Groups are built from fit-query record pools (published train labels). Families are the
same label-free near-duplicate components used by VAR-CE. Siblings are non-relevant pool
members of the positive's family that are not text aliases of any positive.
Counterfactuals are date/duration edits of the positive itself and fill the group to a
fixed width. Counterfactual passages get synthetic negative IDs that never collide with
corpus IDs.
"""

from collections.abc import Mapping, Sequence

from temporalproof.data.splits import normalize
from temporalproof.evaluation.error_decomposition import char_trigrams
from temporalproof.retrieval.version_families import families_from_pairs, pair_similarities
from temporalproof.training.contrastive import Example
from temporalproof.training.counterfactual import counterfactuals


def version_groups(
    query_id: int,
    query: str,
    pool: Sequence[int],
    relevant: set[int],
    texts: Mapping[int, str],
    *,
    tau: float,
    width: int,
    max_siblings: int,
    seed: int,
    synthetic: dict[int, str],
) -> list[Example]:
    """One example per positive; `synthetic` is extended with counterfactual texts."""
    if width < 2 or max_siblings < 0:
        raise ValueError("width must be >= 2 and max_siblings >= 0")
    labels = families_from_pairs(
        len(pool), pair_similarities([char_trigrams(texts[d]) for d in pool]), tau
    )
    family = dict(zip(pool, labels, strict=True))
    alias_keys = {normalize(texts[d]) for d in relevant}
    pool_texts = [texts[d] for d in pool]
    examples = []
    for positive in sorted(d for d in pool if d in relevant):
        siblings = [
            d
            for d in pool
            if d not in relevant
            and family[d] == family[positive]
            and normalize(texts[d]) not in alias_keys
        ][:max_siblings]
        needed = width - 1 - len(siblings)
        variants = counterfactuals(
            texts[positive], needed, f"{seed}:{query_id}:{positive}", forbidden=pool_texts
        )
        if len(variants) < needed:
            continue  # keep every group exactly `width` wide
        synthetic_ids = []
        for i, text in enumerate(variants):
            synthetic_id = -(query_id * 1_000_000 + positive * 10 + i + 1)
            synthetic[synthetic_id] = text
            synthetic_ids.append(synthetic_id)
        examples.append(Example(query_id, query, positive, tuple(siblings + synthetic_ids)))
    return examples
