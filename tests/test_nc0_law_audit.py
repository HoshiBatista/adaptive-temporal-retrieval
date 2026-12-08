import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("law_audit", "experiments/audit_nc0_law.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_exact_overlap_counts_rows_separately_from_unique_texts():
    out = audit.exact_overlap([" A ", "a", "b"], ["a", "B", "c"])
    assert out == {
        "shared_unique_normalized_texts": 2,
        "left_rows_matching": 3,
        "right_rows_matching": 2,
    }


def test_public_audit_is_development_and_contains_only_sample_hashes():
    x = json.loads(Path("experiments/results/nc0_law_content_v1.json").read_text())
    assert x["role"].startswith("audit_development")
    assert x["main_queries"] == 35 and x["documents"] == 43288
    assert sum(x["gold_count_histogram"].values()) == 35
    assert len(x["query_sample_schema_hash_audit"]) == 35
    assert len(x["document_sample_schema_hash_audit"]) == 40
    assert x["retrieval_outcomes_computed"] is False and x["model_inference"] is False
    assert x["exact_normalized_overlap"]["documents_vs_iota"]["shared_unique_normalized_texts"] > 0
    assert all(
        "text" not in row and "query" not in row for row in x["query_sample_schema_hash_audit"]
    )
