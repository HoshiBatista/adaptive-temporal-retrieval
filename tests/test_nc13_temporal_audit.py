import importlib.util
import json

SPEC = importlib.util.spec_from_file_location(
    "nc13_audit", "experiments/audit_nc13_temporal_data.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_prefix_parser_accepts_jsonl_and_array_without_reading_later_labels():
    rows = [{"question": f"literal braces {{ and comma , {i}", "date": "2020"} for i in range(50)]
    for raw in (
        ("\n".join(json.dumps(r) for r in rows) + "\nNOT_JSON_LATER_TEST").encode(),
        (json.dumps(rows)[:-1] + ",NOT_JSON_LATER_TEST").encode(),
    ):
        assert module.prefix_records(raw) == rows
        assert module.prefix_records(raw[:15]) is None


def test_schema_counter_does_not_invent_validity_from_dates_or_offsets():
    summary = module.summarize([{"question": "q", "date": "2020", "answer": {"from": 3, "end": 8}}])
    assert summary["top_level_temporal_named_fields"] == ["date"]
    assert summary["nested_field_types"] == {"answer.from": {"int": 1}, "answer.end": {"int": 1}}
    assert summary["semantic_validity_requires_review"] is True
