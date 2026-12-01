from temporalproof.evaluation.thesis_refs import check, citations, compress, entries, expand


def test_ranges_expand_and_compress():
    assert expand("7, 10") == [7, 10]
    assert expand("32–34, 40") == [32, 33, 34, 40]
    assert compress([3, 1, 2, 5, 7, 8]) == "1–3, 5, 7, 8"


def test_intervals_and_indices_are_not_citations():
    text = "BM25 [1], интервал [+0,127; +0,170], [0,127; 0,170], индекс [0] и [2, 3]."
    assert citations(text, set(range(1, 10))) == [[1], [2, 3]]


def test_entries_keep_continuation_lines_of_any_indent():
    text = "1. Robertson S. BM25 //\n   Foundations. 2009.\n10. Reimers N. SBERT\n    // EMNLP.\n"
    assert entries(text) == {
        1: "Robertson S. BM25 // Foundations. 2009.",
        10: "Reimers N. SBERT // EMNLP.",
    }


def test_committed_bibliography_follows_first_citation_order():
    assert check() == []
