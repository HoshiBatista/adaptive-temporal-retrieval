import json

from temporalproof.evaluation.thesis_numbers import Claim, Value, check, fmt, render


def test_formatting_follows_thesis_typography():
    assert fmt(0.14792, Value("f", (), 4, signed=True)) == "+0,1479"
    assert fmt(-0.0537, Value("f", (), 3, signed=True)) == "−0,054"
    assert fmt(0.0102, Value("f", (), 0, scale=100)) == "1"
    assert fmt(92.06, Value("f", (), 0)) == "92"


def test_check_reports_drift_between_text_and_data(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps({"a": {"delta": 0.1479, "ci": [0.127, 0.170]}}))
    (tmp_path / "ch.md").write_text("Разность\n**Δ = +0,1479 [+0,1270;\n+0,1700]**.")
    claim = Claim(
        "ch.md",
        "**Δ = {} [{}; {}]**",
        (
            Value("r.json", ("a", "delta"), signed=True),
            Value("r.json", ("a", "ci", 0), signed=True),
            Value("r.json", ("a", "ci", 1), signed=True),
        ),
    )
    assert render(claim, tmp_path) == "**Δ = +0,1479 [+0,1270; +0,1700]**"
    assert check([claim], tmp_path, tmp_path) == []
    (tmp_path / "r.json").write_text(json.dumps({"a": {"delta": 0.15, "ci": [0.127, 0.170]}}))
    assert check([claim], tmp_path, tmp_path) == [
        "ch.md: expected «**Δ = +0,1500 [+0,1270; +0,1700]**»"
    ]


def test_committed_thesis_matches_committed_aggregates():
    assert check() == []


def test_english_fc_abstract_matches_the_same_frozen_contrasts():
    from pathlib import Path

    from temporalproof.evaluation.thesis_numbers import FC_CONTRASTS, normalise

    summary = json.loads(Path("experiments/results/final_cuda_v1/test.json").read_text())
    text = normalise(Path("docs/thesis/00_abstract.md").read_text())
    for code, name in zip(("F1", "F2", "F3"), FC_CONTRASTS, strict=True):
        c = summary["result"]["contrasts"][name]
        low, high = c["interval_0.9833"]
        expected = f"{code}: {c['delta']:+.4f} [{low:+.4f}, {high:+.4f}]"
        assert expected.replace("-", "−") in text

    means = summary["result"]["means"]
    expected_means = (
        f"nDCG@10 of {means['e5_zero_shot_hybrid']['ndcg_at_10']:.4f} for the "
        f"zero-shot hybrid, {means['fast']['ndcg_at_10']:.4f} for fast, "
        f"{means['var_ce']['ndcg_at_10']:.4f} for VAR-CE and "
        f"{means['global_fused']['ndcg_at_10']:.4f} for global fusion"
    )
    assert expected_means in text

    gfl = json.loads(Path("experiments/results/global_latency_v1.json").read_text())
    latency = gfl["summary"]["methods"]["global_fused"]["latency"]
    assert (f"global-fusion p50/p95 at {latency['p50_ms']:.0f}/{latency['p95_ms']:.0f} ms") in text


def test_english_nc13_abstract_matches_the_same_measured_http_export():
    from pathlib import Path

    from temporalproof.evaluation.thesis_numbers import normalise

    result = json.loads(Path("experiments/results/nc13_api_v1.json").read_text())
    method = result["methods"]["adaptive_c1"]
    quality = result["analysis"]["policies"]["adaptive"]["ndcg_at_10"]
    text = normalise(Path("docs/thesis/00_abstract.md").read_text())
    assert f"nDCG@10 {quality:.6f} with {method['mean_ce_pairs']:.0f} CE pairs" in text
    assert f"{method['p50_ms']:.2f}/{method['p95_ms']:.2f} ms" in text
