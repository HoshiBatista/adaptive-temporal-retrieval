import pytest

from temporalproof.evaluation.category_slices import canonical_category, slices


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Queries requiring implicit time context", "implicit_time"),
        ("쿼리에서 암시적 시간 Context가 필요한 경우", "implicit_time"),
        ("Exemptions", "exemptions"),
        ("Policies with multiple versions", "multiple_versions"),
        ("서비스 이용 제한에 대한 정책의 여러 버전", "multiple_versions"),
        ("Emergency or temporary policies", "emergency_temporary"),
        ("비상 또는 임시 정책", "emergency_temporary"),
        ("Historical, retrospective fact", "historical"),
        ("歴史的, 回顧的事實", "historical"),
        ("Name/code/content changes of policies", "content_changes"),
        ("내용 변경", "content_changes"),
        ("something else", "other"),
    ],
)
def test_category_variants_map_to_canonical_types(raw, expected):
    assert canonical_category(raw) == expected


def test_slices_report_per_category_and_overall_paired_deltas():
    rows = [
        {"query_id": q, "a": {"m": 0.2}, "b": {"m": 0.2 + d}}
        for q, d in ((1, 0.1), (2, 0.3), (3, -0.1), (4, 0.0))
    ]
    categories = {1: "historical", 2: "historical", 3: "exemptions", 4: "exemptions"}
    groups = {q: f"g{q}" for q in range(1, 5)}
    out = slices(rows, categories, groups, "b", "a", "m", samples=200)
    assert out["historical"]["delta"] == pytest.approx(0.2)
    assert out["exemptions"]["gains_regressions"] == [0, 1]
    assert out["all"]["queries"] == 4
