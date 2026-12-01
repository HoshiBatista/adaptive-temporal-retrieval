from pathlib import Path

import numpy as np
import pytest

from temporalproof.evaluation.final_cuda import (
    ARMS,
    CONTRASTS,
    FinalCudaConfig,
    main,
    paired,
)

CONFIG = Path("configs/experiments/cuda_20261201/final_cuda_fc.json")


def test_frozen_config_matches_the_internal_dev_component_settings():
    config = FinalCudaConfig.model_validate_json(CONFIG.read_text())
    assert (config.alpha, config.tau, config.head_depth, config.touch_top) == (0.25, 0.5, 100, 10)
    assert config.r2b_run.endswith("r2b_full_v1") and config.r3_run.endswith("r3_full_v1")
    assert config.family_size == len(CONTRASTS) == 3


def test_contrasts_only_use_declared_arms():
    assert all(a in ARMS and b in ARMS for a, b in CONTRASTS.values())


def test_paired_reports_bonferroni_confirmation():
    config = FinalCudaConfig.model_validate_json(CONFIG.read_text())
    labels = [str(i) for i in range(30)]
    up = paired(np.full(30, 0.5), np.full(30, 0.4), labels, config)
    assert up["confirmed"] and up["delta"] == pytest.approx(0.1)
    assert not paired(np.full(30, 0.4), np.full(30, 0.4), labels, config)["confirmed"]


@pytest.mark.parametrize(
    "extra",
    [[], ["--smoke"], ["--device", "cpu", "--confirm-single-use"]],
)
def test_test_job_requires_explicit_single_use_and_never_runs_in_smoke(tmp_path, extra):
    with pytest.raises(SystemExit):
        main(
            ["--config", str(CONFIG), "--job", "test", "--output-dir", str(tmp_path / "x"), *extra]
        )
