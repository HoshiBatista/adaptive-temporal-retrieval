import importlib.util
from pathlib import Path

import pytest

from temporalproof.training.contrastive import FinetuneConfig

SPEC = importlib.util.spec_from_file_location("quota_queue", "experiments/run_nc_full_quota.py")
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


def test_frozen_configs_change_only_quota_and_preserve_full_schedule():
    for seed, path in queue.configurations().items():
        base = Path("configs/experiments/cuda_20261201") / (
            "r2b_e5_finetune.json" if seed == 1729 else f"seed{seed}_r2b.json"
        )
        a = FinetuneConfig.model_validate_json(base.read_text())
        b = FinetuneConfig.model_validate_json(path.read_text())
        queue.verify_config_pair(a, b)
        assert b.seed == seed and b.device == "cuda" and b.stop_after_epoch is None


@pytest.mark.parametrize(
    "field,value",
    [("batch_size", 16), ("max_epochs", 1), ("alias_protection", False), ("temperature", 0.1)],
)
def test_additional_training_changes_are_rejected(field, value):
    a = FinetuneConfig(device="cuda")
    b = FinetuneConfig.model_validate(
        a.model_dump() | {"sibling_negatives": 0, "rank_negatives": 7, field: value}
    )
    with pytest.raises(ValueError):
        queue.verify_config_pair(a, b)
