import numpy as np
import pytest

pytest.importorskip("temporalproof_bm25", reason="optional rust extra not built")

from rank_bm25 import BM25Okapi  # noqa: E402

from temporalproof.data.timelyqa import Document  # noqa: E402
from temporalproof.retrieval.korean_bm25 import TokenizedBM25  # noqa: E402
from temporalproof.retrieval.rust_bm25 import RustTokenizedBM25  # noqa: E402


def _bits(values) -> np.ndarray:
    return np.asarray(values, dtype="<f8").view("<u8")


@pytest.mark.parametrize("seed", range(25))
def test_scores_are_bit_identical_to_rank_bm25_on_random_corpora(seed):
    from temporalproof_bm25 import Bm25Okapi

    rng = np.random.default_rng(seed)
    vocabulary = [f"w{i}" for i in range(rng.integers(3, 12))]
    corpus = [
        [str(w) for w in rng.choice(vocabulary, size=rng.integers(0, 9))]
        for _ in range(rng.integers(2, 40))
    ]
    if not any(corpus):
        corpus[0] = ["w0"]
    reference = BM25Okapi(corpus)
    index = Bm25Okapi(corpus)
    assert index.average_idf == reference.average_idf
    for _ in range(5):
        query = [str(w) for w in rng.choice(vocabulary + ["unknown"], size=rng.integers(0, 6))]
        rust = np.frombuffer(index.scores(query), dtype="<f8")
        assert np.array_equal(_bits(rust), _bits(reference.get_scores(query)))


def test_rankings_match_the_python_tokenized_index_including_ties():
    docs = [
        Document(global_doc_id=i, text=t)
        for i, t in enumerate(
            ["휴직 규정", "휴직 규정", "연차 규정", "휴직", "기타", "기타 문서", "연차"], start=10
        )
    ]
    python = TokenizedBM25(docs, str.split)
    rust = RustTokenizedBM25(docs, str.split)
    for query in ["휴직", "규정 연차", "없음", "휴직 휴직 기타"]:
        assert rust.search(query, 7) == python.search(query, 7)
        assert np.array_equal(_bits(rust.scores(query)), _bits(python.scores(query)))


def test_pretokenized_corpus_must_align():
    docs = [Document(global_doc_id=1, text="a")]
    with pytest.raises(ValueError, match="align"):
        RustTokenizedBM25(docs, str.split, corpus_tokens=[["a"], ["b"]])
    with pytest.raises(ValueError, match="top_k"):
        RustTokenizedBM25(docs, str.split).search("a", 0)
