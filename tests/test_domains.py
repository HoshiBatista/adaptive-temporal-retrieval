import io
import json

import pytest

from temporalproof.data.domains import DOMAINS, TRANSFER_DOMAINS, records_from_text
from temporalproof.data.timelyqa import DatasetError
from temporalproof.evaluation.transfer_audit import hangul_share, sample_ids, similarity_summary


def _line(extra: dict) -> str:
    doc = {"global_doc_id": 1, "text": "문서", "doc_insert_time": "2022-01-01 00:00:00"} | extra
    record = {
        "index": 0,
        "category": "c",
        "query_ko": "질문",
        "answer": "a",
        "query_insert_time": "2023-01-01 00:00:00",
        "docs_ko": [doc],
        "gold_docs_final": [0],
        "gold_docs_final_global": [1],
    }
    return json.dumps(record, ensure_ascii=False) + "\n"


def test_listed_document_fields_are_dropped_and_counted():
    records, report = records_from_text(io.StringIO(_line({"doc_id": "x"})), ("doc_id",))
    assert records[0].docs_ko[0].global_doc_id == 1
    assert report == {"dropped_document_fields": {"doc_id": 1}}


def test_unlisted_unknown_fields_still_fail_the_strict_adapter():
    with pytest.raises((DatasetError, ValueError)):
        records_from_text(io.StringIO(_line({"doc_id": "x"})), ())


def test_transfer_domains_exclude_the_development_domain():
    assert "company_policies" not in TRANSFER_DOMAINS
    assert set(TRANSFER_DOMAINS) <= set(DOMAINS)


def test_audit_helpers():
    assert hangul_share(["한국어", "english"]) == 0.5
    assert sample_ids([3, 1, 2], "t", 2) == sample_ids([1, 2, 3], "t", 2)
    summary = similarity_summary([0.2, 0.75, 0.95])
    assert summary["at_least_0.7"] == 2 and summary["at_least_0.9"] == 1
