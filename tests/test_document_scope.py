from types import SimpleNamespace

import pytest

from temporalproof.data.timelyqa import Document
from temporalproof.evaluation.pair_logistic import document_population


def test_corpus_scope_preserves_ids_and_uses_no_labels():
    a = Document(global_doc_id=1, text="same text")
    b = Document(global_doc_id=2, text="same text")
    c = Document(global_doc_id=3, text="other text")
    rows = [SimpleNamespace(index=1, docs_ko=[a, c]), SimpleNamespace(index=2, docs_ko=[b])]
    assert document_population(rows, {1}, "corpus") == [a, c, b]
    assert document_population(rows, {1}, "train") == [c]


def test_invalid_document_scope_is_rejected():
    with pytest.raises(ValueError):
        document_population([], set(), "unknown")
