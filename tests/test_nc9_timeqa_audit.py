import importlib.util

import pytest

SPEC = importlib.util.spec_from_file_location("timeqa_audit", "experiments/audit_nc9_timeqa.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_published_span_offsets_and_temporal_pair_unit():
    rows = [
        {
            "index": "article",
            "paras": ["Alpha", "Beta"],
            "questions": [
                ["Who in 2000?", [{"para": 0, "from": 0, "end": 5, "answer": "Alpha"}]],
                ["Who in 2001?", [{"para": 1, "from": 0, "end": 4, "answer": "Beta"}]],
            ],
        }
    ]
    result = audit.summarize(rows)
    assert result["counts"]["span_exact_exclusive"] == 2
    assert result["counts"]["disjoint_gold_para_pairs"] == 1
    assert not result["native_document_valid_intervals_observed"]
    assert len(result["selected_article_id_sha256"]) == 1
    with pytest.raises(ValueError, match="duplicate"):
        audit.summarize(rows * 2)
