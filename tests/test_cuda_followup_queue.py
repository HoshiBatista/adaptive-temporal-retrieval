import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("followup_queue", "experiments/run_cuda_followup.py")
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


def test_followup_runs_transfer_before_seed_jobs_and_latency_last():
    jobs = queue.jobs()
    names = [j["name"] for j in jobs]
    assert names == [
        "transfer",
        "router_analysis",
        "seed1730_r2b",
        "seed1730_r3",
        "seed1730_var_ce",
        "seed1731_r2b",
        "seed1731_r3",
        "seed1731_var_ce",
        "robustness_analysis",
        "request_latency",
        "latency_analysis",
    ]
    assert len({j["output"] for j in jobs}) == len(jobs)
    assert not any("final_test" in " ".join(j["command"]) for j in jobs)
    for seed in (1730, 1731):
        r3 = next(j for j in jobs if j["name"] == f"seed{seed}_r3")
        assert r3["command"][-2:] == ["--r2b-dir", str(queue.ROOT / f"robustness/seed{seed}/r2b")]


def test_seed_variants_preserve_procedure_except_seed_and_dependencies():
    for seed in (1730, 1731):
        for name, base in [
            ("r2b", "r2b_e5_finetune"),
            ("r3", "r3_cross_encoder"),
            ("var_ce", "var_ce_frozen"),
        ]:
            config = json.loads((queue.CONFIGS / f"seed{seed}_{name}.json").read_text())
            reference = json.loads((queue.CONFIGS / f"{base}.json").read_text())
            assert config["seed"] == seed
            changed = {k for k in config if config[k] != reference[k]}
            assert changed <= ({"seed", "r2b_run", "r3_run"} if name == "var_ce" else {"seed"})
            assert config["device"] == "cuda"


def test_combined_config_has_fixed_non_synthetic_var_arm():
    from temporalproof.evaluation.transfer_t1 import TransferConfig

    config = TransferConfig.model_validate_json((queue.CONFIGS / "t1_combined.json").read_text())
    assert config.var_alpha == 0.25 and config.var_tau == 0.5 and config.family_depth == 100
    assert config.touch_top == 10 and config.min_family_size == 2
    assert config.domains == ("university", "terms_of_service", "law")
    manifest = json.loads((queue.CONFIGS / "combined_frozen_inputs.json").read_text())
    assert str(queue.CONFIGS / "t1_combined.json") in manifest
    assert all(len(value) == 64 for value in manifest.values())
    assert Path("docs/combined_cuda_protocol.md").exists()


def test_heldout_queue_refuses_dirty_or_unpushed_code_before_planning(tmp_path, monkeypatch):
    import sys

    import pytest

    monkeypatch.setattr(queue.subprocess, "run", lambda *args, **kwargs: None)

    def output(args, **kwargs):
        if args[:2] == ["git", "status"]:
            return " M src/changed.py\n"
        return "same-head\n"

    monkeypatch.setattr(queue.subprocess, "check_output", output)
    monkeypatch.setattr(queue, "jobs", lambda: pytest.fail("must refuse before planning/inference"))
    monkeypatch.setattr(sys, "argv", ["queue", "--queue-dir", str(tmp_path / "queue")])
    with pytest.raises(ValueError, match="clean, pushed HEAD"):
        queue.main()
    assert not (tmp_path / "queue").exists()
