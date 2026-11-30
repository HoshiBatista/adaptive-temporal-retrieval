"""Rust-backed drop-in for `TokenizedBM25` (optional `rust` extra).

Scores are bit-identical to `rank_bm25.BM25Okapi`; ordering matches `TokenizedBM25`
(score descending, then global document ID). Tokenization stays in Python.
"""

from collections.abc import Sequence

import numpy as np

from temporalproof.data.timelyqa import Document
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.korean_bm25 import Tokenizer


class RustTokenizedBM25:
    def __init__(
        self,
        documents: Sequence[Document],
        tokenize: Tokenizer,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
        corpus_tokens: Sequence[list[str]] | None = None,
    ) -> None:
        from temporalproof_bm25 import Bm25Okapi

        if not documents or len({doc.global_doc_id for doc in documents}) != len(documents):
            raise ValueError("documents must be nonempty and have unique IDs")
        ordered = sorted(documents, key=lambda doc: doc.global_doc_id)
        if corpus_tokens is None:
            corpus_tokens = [tokenize(doc.text) for doc in ordered]
        elif len(corpus_tokens) != len(ordered):
            raise ValueError("pre-tokenized corpus must align with ID-sorted documents")
        if not any(corpus_tokens):
            raise ValueError("corpus must contain at least one token")
        self.tokenize = tokenize
        self.doc_ids = np.array([doc.global_doc_id for doc in ordered], dtype=np.int64)
        self.index = Bm25Okapi([list(t) for t in corpus_tokens], k1=k1, b=b, epsilon=epsilon)

    def scores(self, query: str) -> np.ndarray:
        return self.scores_tokens(self.tokenize(query))

    def scores_tokens(self, tokens: list[str]) -> np.ndarray:
        return np.frombuffer(self.index.scores(tokens), dtype="<f8").copy()

    def search(self, query: str, top_k: int) -> list[Hit]:
        return self.search_tokens(self.tokenize(query), top_k)

    def search_tokens(self, tokens: list[str], top_k: int) -> list[Hit]:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        positions, scores = self.index.top_k(tokens, top_k)
        return [Hit(int(self.doc_ids[p]), float(s)) for p, s in zip(positions, scores, strict=True)]
