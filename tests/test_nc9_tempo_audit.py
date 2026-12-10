import importlib.util
from pathlib import Path

from temporalproof.data.splits import build_groups


def test_hash_projection_retains_shared_evidence_and_date_template_groups(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    spec = importlib.util.spec_from_file_location("audit_tempo", "experiments/audit_nc9_tempo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    shared = module.text_hash(" Evidence  Text ")
    assert shared == module.text_hash("evidence text")
    rows = [
        module.projected_row(0, "What changed in 2000?", [shared]),
        module.projected_row(1, "What changed in 2001?", ["another"]),
        module.projected_row(2, "Completely unrelated topic", [shared]),
        module.projected_row(3, "How to grow plants?", ["independent"]),
    ]
    groups, _ = build_groups(rows)
    assert groups == [[0, 1, 2], [3]]
