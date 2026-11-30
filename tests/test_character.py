from temporalproof.data.timelyqa import Document
from temporalproof.retrieval.character import CharacterBM25, trigram_text


def test_trigrams_ignore_spacing_and_normalize_unicode():
    assert trigram_text("휴직 신청") == trigram_text("휴직신청")
    assert trigram_text("ＡＢＣ") == "abc"
    assert trigram_text("가") == "가"


def test_character_search_recovers_cross_spacing_without_mutating_input():
    docs = [
        Document(global_doc_id=1, text="휴직신청기간"),
        Document(global_doc_id=2, text="교육자료"),
        Document(global_doc_id=3, text="차량관리"),
    ]
    original = [doc.model_dump() for doc in docs]
    index = CharacterBM25(docs)
    assert index.search("휴직 신청 기간", 1)[0].doc_id == 1
    assert [doc.model_dump() for doc in docs] == original
