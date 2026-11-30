import json

import numpy as np
import pytest

from temporalproof.data.timelyqa import DatasetError, Document, QueryRecord
from temporalproof.evaluation.transfer_t1 import (
    TransferConfig,
    frozen_inputs,
    grouped_interval_at,
    paired,
    query_groups,
    zero_shot_sample,
)
from temporalproof.routing.cross_validation import grouped_interval

CONFIG = {"r2b_run": "a", "r3_run": "b", "r4_run": "c", "grouping": "g"}


def test_interval_at_95_matches_the_project_bootstrap_exactly():
    rng = np.random.default_rng(0)
    values = rng.normal(size=60)
    groups = [f"g{i // 2}" for i in range(60)]
    assert grouped_interval_at(values, groups, 1729, 500, 0.95) == grouped_interval(
        values, groups, 1729, 500
    )


def test_adjusted_interval_is_wider_than_95():
    rng = np.random.default_rng(1)
    values = rng.normal(0.1, 1, size=80)
    groups = [str(i) for i in range(80)]
    narrow = grouped_interval_at(values, groups, 1, 1000, 0.95)
    wide = grouped_interval_at(values, groups, 1, 1000, 1 - 0.05 / 3)
    assert wide[0] <= narrow[0] and wide[1] >= narrow[1]


def test_paired_reports_family_decision_from_adjusted_bound():
    config = TransferConfig(**CONFIG, bootstrap_samples=200)
    labels = [str(i) for i in range(40)]
    result = paired(np.full(40, 0.6), np.full(40, 0.4), labels, config)
    assert result["family_positive"] and result["delta"] == pytest.approx(0.2)
    assert result["gains_regressions_unchanged"] == [40, 0, 0]
    flat = paired(np.full(40, 0.4), np.full(40, 0.4), labels, config)
    assert not flat["family_positive"]


def test_zero_shot_sample_is_deterministic_and_domain_specific():
    ids = list(range(100))
    first = zero_shot_sample(ids, "law", 10, 1729)
    assert first == zero_shot_sample(list(reversed(ids)), "law", 10, 1729)
    assert first != zero_shot_sample(ids, "university", 10, 1729)
    assert first == sorted(first) and len(first) == 10


def test_query_groups_keep_duplicate_queries_together():
    def record(index, query):
        return QueryRecord(
            index=index,
            category="c",
            query_ko=query,
            answer="a",
            docs_ko=[Document(global_doc_id=index + 100, text=f"문서 {index}")],
            gold_docs_final=[0],
            gold_docs_final_global=[index + 100],
        )

    groups = query_groups([record(0, "같은 질문"), record(1, "같은 질문"), record(2, "다른")], "d")
    assert groups[0] == groups[1] != groups[2]
    assert groups[0].startswith("d:")


def _write(tmp_path, name, payload):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps(payload))
    return folder


def test_frozen_inputs_refuse_smoke_runs(tmp_path):
    r2b = _write(tmp_path, "r2b", {"stage": "R2b", "smoke": True})
    r3 = _write(tmp_path, "r3", {"stage": "R3", "smoke": False})
    r4 = _write(tmp_path, "r4", {"stage": "R4", "smoke": False})
    config = TransferConfig(r2b_run=str(r2b), r3_run=str(r3), r4_run=str(r4), grouping="g")
    with pytest.raises(DatasetError, match="smoke"):
        frozen_inputs(config, allow_smoke=False)


def test_config_matches_committed_protocol_file():
    from pathlib import Path

    config = TransferConfig.model_validate_json(
        Path("configs/experiments/t1_transfer.json").read_text()
    )
    assert config.domains == ("university", "terms_of_service", "law")
    assert config.router_budget == 0.25 and config.family_size == 3
