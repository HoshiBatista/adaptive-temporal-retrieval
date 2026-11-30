import json

import pytest

from temporalproof.data.timelyqa import DatasetError
from temporalproof.evaluation.r2b_ablation import changed_fields, contrast, load_run


def test_changed_fields_detects_only_differences():
    assert changed_fields({"a": 1, "b": 2}, {"a": 1, "b": 3}) == {"b"}
    assert changed_fields({"a": 1}, {"a": 1, "c": False}) == {"c"}


def test_contrast_reports_bonferroni_interval_for_the_family():
    result = contrast([0.6] * 20, [0.4] * 20, [str(i) for i in range(20)], 4)
    assert result["delta"] == pytest.approx(0.2)
    assert "interval_0.9875" in result


def _run(folder, **summary):
    folder.mkdir()
    base = {"stage": "R2b", "smoke": False, "selected_epoch": 1, "config": {"stop_after_epoch": 1}}
    (folder / "summary.json").write_text(json.dumps(base | summary))
    (folder / "validation_per_query.jsonl").write_text(json.dumps({"query_id": 1}) + "\n")
    return folder


def test_load_run_accepts_one_epoch_runs(tmp_path):
    _, rows = load_run(_run(tmp_path / "ok"))
    assert list(rows) == [1]


@pytest.mark.parametrize("summary", [{"selected_epoch": 3}, {"smoke": True}, {"stage": "R3"}])
def test_load_run_refuses_full_smoke_or_foreign_runs(tmp_path, summary):
    with pytest.raises(DatasetError):
        load_run(_run(tmp_path / "bad", **summary))
