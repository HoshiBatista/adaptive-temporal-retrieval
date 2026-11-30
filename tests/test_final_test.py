from pathlib import Path

import pytest

from temporalproof.evaluation.final_test import FAMILY_NAMES, main
from temporalproof.evaluation.transfer_t1 import FAMILIES, TransferConfig

CONFIG = Path("configs/experiments/f1_final_test.json")


def test_final_config_is_company_only_and_reranks_all_test_queries():
    config = TransferConfig.model_validate_json(CONFIG.read_text())
    assert config.domains == ("company_policies",)
    assert config.ce_zero_shot_sample_per_domain == 447
    assert config.family_size == 3 and config.router_budget == 0.25


def test_every_transfer_family_has_a_final_name():
    assert set(FAMILY_NAMES) == set(FAMILIES)


def test_overrides_require_smoke(tmp_path):
    with pytest.raises(SystemExit):
        main(["--config", str(CONFIG), "--output-dir", str(tmp_path / "x"), "--device", "cpu"])
