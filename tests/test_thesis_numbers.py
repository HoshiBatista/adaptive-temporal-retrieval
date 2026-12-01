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
