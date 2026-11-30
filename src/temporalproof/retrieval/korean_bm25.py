"""Morphology-aware Korean BM25: Kiwi content morphemes with number+unit tokens."""

from collections.abc import Callable, Iterable, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from temporalproof.data.timelyqa import Document
from temporalproof.retrieval.bm25 import Hit

TOKENIZER_VERSION = "kiwi_content_morphemes_number_unit_v1"
# Nouns, numerals, pronouns, roots, verb/adjective stems, foreign/hanja/number tokens.
KEEP_TAGS = frozenset({"NNG", "NNP", "NNB", "NR", "NP", "XR", "VV", "VA", "SL", "SH", "SN"})
Tokenizer = Callable[[str], list[str]]


def content_tokens(morphemes: Iterable[tuple[str, str]]) -> list[str]:
    """Keep content morphemes; merge a number with an immediately following unit noun."""
    tokens: list[str] = []
    previous_number = False
    for form, tag in morphemes:
        if tag == "NNB" and previous_number:
            tokens[-1] += form
            previous_number = False
            continue
        previous_number = tag == "SN"
        if tag in KEEP_TAGS:
            tokens.append(form.casefold())
    return tokens


class KiwiTokenizer:
    """Deterministic wrapper; the Kiwi model ships with the pinned kiwipiepy-model wheel."""

    def __init__(self) -> None:
        from kiwipiepy import Kiwi

        self._kiwi = Kiwi(num_workers=0)

    def __call__(self, text: str) -> list[str]:
        return content_tokens((t.form, t.tag) for t in self._kiwi.tokenize(text))

    def batch(self, texts: Sequence[str]) -> list[list[str]]:
        return [self(text) for text in texts]


class TokenizedBM25:
    """BM25 over an injected tokenizer; ordering matches `BM25Retriever` (score, then ID)."""

    def __init__(
        self,
        documents: Sequence[Document],
        tokenize: Tokenizer,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        if not documents or len({doc.global_doc_id for doc in documents}) != len(documents):
            raise ValueError("documents must be nonempty and have unique IDs")
        ordered = sorted(documents, key=lambda doc: doc.global_doc_id)
        corpus = [tokenize(doc.text) for doc in ordered]
        if not any(corpus):
            raise ValueError("corpus must contain at least one token")
        self.tokenize = tokenize
        self.doc_ids = np.array([doc.global_doc_id for doc in ordered], dtype=np.int64)
        self.index = BM25Okapi(corpus, k1=k1, b=b, epsilon=epsilon)

    def scores(self, query: str) -> np.ndarray:
        tokens = self.tokenize(query)
        if not tokens:
            return np.zeros(len(self.doc_ids))
        scores = self.index.get_scores(tokens)
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite BM25 scores")
        return scores

    def search(self, query: str, top_k: int) -> list[Hit]:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        scores = self.scores(query)
        order = np.lexsort((self.doc_ids, -scores))[:top_k]
        return [Hit(int(self.doc_ids[i]), float(scores[i])) for i in order]
