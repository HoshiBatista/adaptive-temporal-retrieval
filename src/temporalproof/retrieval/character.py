"""Character-trigram BM25 with NFKC normalization and whitespace removal."""

import unicodedata
from collections.abc import Sequence

from temporalproof.data.timelyqa import Document
from temporalproof.retrieval.bm25 import BM25Retriever


def trigram_text(text: str) -> str:
    normalized = "".join(unicodedata.normalize("NFKC", text).casefold().split())
    if len(normalized) < 3:
        return normalized
    return " ".join(normalized[i : i + 3] for i in range(len(normalized) - 2))


class CharacterBM25(BM25Retriever):
    def __init__(self, documents: Sequence[Document], **kwargs):
        transformed = [doc.model_copy(update={"text": trigram_text(doc.text)}) for doc in documents]
        super().__init__(transformed, **kwargs)

    def search(self, query: str, top_k: int):
        return super().search(trigram_text(query), top_k)
