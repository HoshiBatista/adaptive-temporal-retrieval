import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("experiments").resolve()))
SPEC = importlib.util.spec_from_file_location(
    "nc14_gate", "experiments/audit_nc14_temporal_gate.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_complete_months_survive_truncated_utf8_without_corrupting_records():
    first = {"sort_key": [1, 1, 1], "versions": [{"annals": [{"text": "春"}]}]}
    raw = ('{"time_mapping":{"春":' + json.dumps(first) + ',"秋":').encode()
    assert module.meta_months(raw + "秋".encode()[:1]) == [first]


def test_parser_stops_at_mapping_end():
    row = {"sort_key": [1, 1, 2], "versions": []}
    raw = json.dumps({"time_mapping": {"month": row}, "other": {"ignored": True}}).encode()
    assert module.meta_months(raw) == [row]
