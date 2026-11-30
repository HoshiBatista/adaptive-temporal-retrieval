import pytest
from pydantic import ValidationError

from temporalproof.data.tempo import TempoDocument, TempoExample, masked_ranking, validate_corpus
from temporalproof.evaluation.tempo_transfer import metrics


def example(**kwargs):
    return TempoExample.model_validate(
        {
            "id": "query",
            "query": "synthetic question",
            "gold_ids": ["a"],
            "gold_answers": [],
            "negative_ids": ["b"],
            **kwargs,
        }
    )


def test_native_string_ids_and_judgment_integrity():
    documents = [TempoDocument(id=i, content="synthetic passage") for i in ("a", "b")]
    validate_corpus(documents, [example()])
    with pytest.raises(ValueError, match="positive ID absent"):
        validate_corpus(documents[1:], [example()])
    with pytest.raises(ValueError, match="unique IDs"):
        validate_corpus([documents[0], documents[0]], [example()])


@pytest.mark.parametrize(
    "fields",
    [
        {"gold_ids": []},
        {"gold_ids": [1]},
        {"gold_ids": [""]},
        {"negative_ids": ["a"]},
        {"gold_ids": ["a", "a"]},
    ],
)
def test_bad_judgments_rejected(fields):
    with pytest.raises(ValidationError):
        example(**fields)


def test_benchmark_mask_is_explicit_and_backfills_from_full_ranking():
    ranking = [2, 1, 3, 4]
    assert masked_ranking(ranking, {1, 2})[:2] == [3, 4]
    assert ranking == [2, 1, 3, 4]
    assert metrics(ranking[:2], {3})["ndcg_at_10"] == 0
    assert metrics(masked_ranking(ranking, {1, 2}), {3})["ndcg_at_10"] == 1


def test_na_exclusion_sentinel_does_not_require_corpus_document():
    validate_corpus(
        [TempoDocument(id="a", content="synthetic passage")], [example(negative_ids=["N/A"])]
    )
