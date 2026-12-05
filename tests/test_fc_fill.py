import json

import pytest

from temporalproof.data.source import sha256_file
from temporalproof.evaluation import fc_fill
from temporalproof.evaluation.fc_fill import CONTRASTS, DOMAINS, check, interval, num, verdict

POWER = {
    "contrasts": {
        "F1_fast_vs_zero_shot_hybrid": {"power": {"validation estimate": 1.0}},
        "F2_var_ce_vs_fast": {"power": {"Mac validation": 0.44, "pooled transfer (VAR-M)": 0.067}},
        "F3_global_fused_vs_fast": {"power": {"N1 outer": 0.965}},
    }
}


def contrast(delta: float, low: float, high: float) -> dict:
    return {
        "candidate": 0.3 + delta,
        "control": 0.3,
        "delta": delta,
        "interval_95": [low, high],
        "interval_0.9833": [low, high],
        "gains_regressions_unchanged": [10, 5, 432],
    }


def summary(job: str, deltas: dict, queries: int = 447, groups: int = 435, **extra) -> dict:
    return {
        "job": job,
        "smoke": False,
        "primary": job == "test",
        "config": dict(fc_fill.FROZEN),
        "result": {
            "query_count": queries,
            "group_count": groups,
            "contrasts": {name: contrast(*deltas[name]) for name in CONTRASTS},
        },
        **extra,
    }


OUTCOME = {
    "F1_fast_vs_zero_shot_hybrid": (0.15, 0.12, 0.18),
    "F2_var_ce_vs_fast": (0.001, -0.002, 0.004),
    "F3_global_fused_vs_fast": (-0.03, -0.05, -0.01),
}


def all_summaries(**test_extra) -> dict:
    out = {
        "test": summary("test", OUTCOME, **test_extra),
        "validation": summary("validation", OUTCOME),
    }
    for job in DOMAINS:
        out[job] = summary(job.replace("transfer_", "transfer:"), OUTCOME, 3000, 900)
    return out


def test_number_and_interval_formatting_is_russian():
    assert num(0.34119) == "0,3412"
    assert num(-0.0021, signed=True) == "−0,0021"
    assert interval([-0.0017, 0.0029]) == "[−0,0017; +0,0029]"


def test_verdict_has_three_states():
    assert verdict([0.001, 0.01]) == 0
    assert verdict([-0.001, 0.01]) == 1
    assert verdict([-0.02, -0.001]) == 2


def test_frozen_summaries_pass_and_deviations_are_refused():
    summaries = all_summaries()
    assert all(not check(summaries[job], job) for job in summaries)
    smoke = summary("test", OUTCOME) | {"smoke": True}
    assert any("smoke" in p for p in check(smoke, "test"))
    drifted = summary("test", OUTCOME)
    drifted["config"]["alpha"] = 0.5
    assert any("alpha" in p for p in check(drifted, "test"))
    assert any("queries" in p for p in check(summary("test", OUTCOME, 20, 20), "test"))


def test_render_preserves_frozen_decisions_with_bounded_interpretation():
    text = fc_fill.render(all_summaries(), POWER)
    assert (
        "| **F1** Дообученный гибрид − гибрид без дообучения | 0,4500 | 0,3000 | +0,1500 |" in text
    )
    assert "Выигрыш VAR-CE на тесте не установлен: интервал включает ноль" in text
    assert "На этой тестовой выборке глобальное слияние хуже быстрого пути" in text
    assert "Глобальное слияние переносится на 0 из 3 доменов" in text
    assert (
        "F1 +0.1500, confirmed; F2 +0.0010, not established; F3 -0.0300, harm established" in text
    )
    assert "<tr><td>VAR-CE − быстрый путь</td><td>+0,0010 [−0,0020; +0,0040]</td>" in text


def test_main_requires_the_current_protocol(tmp_path):
    results = tmp_path / "final_cuda_v1"
    results.mkdir()
    for stale in (True, False):
        protocol = "0" * 64 if stale else sha256_file(fc_fill.PROTOCOL)
        for job, data in all_summaries(protocol_sha256=protocol).items():
            (results / f"{job}.json").write_text(json.dumps(data))
        out = tmp_path / f"fill_{stale}.md"
        if stale:
            with pytest.raises(SystemExit, match="protocol_sha256"):
                fc_fill.main(["--results-dir", str(results), "--output", str(out)])
            assert not out.exists()
        else:
            assert fc_fill.main(["--results-dir", str(results), "--output", str(out)]) == 0
            assert "## 6.6" in out.read_text()


def test_fusion_readings_do_not_infer_var_superiority_or_effect_bound_from_power():
    summaries = all_summaries()
    name = "F3_global_fused_vs_fast"
    summaries["test"]["result"]["contrasts"][name] = contrast(0.02, 0.001, 0.04)
    positive = fc_fill.render(summaries, POWER)
    assert "против быстрого пути подтверждён" in positive
    assert "Прямое статистическое превосходство над VAR-CE" in positive
    assert "является лучшим дорогим путём" not in positive
    summaries["test"]["result"]["contrasts"][name] = contrast(0.01, -0.01, 0.03)
    inconclusive = fc_fill.render(summaries, POWER)
    assert "не задаёт верхнюю границу истинного эффекта" in inconclusive
    assert "вероятно, меньше 0,02" not in inconclusive
    assert "не доказывает отсутствие эффекта или эквивалентность" in inconclusive
