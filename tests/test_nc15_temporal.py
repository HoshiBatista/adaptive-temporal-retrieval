import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path("experiments").resolve()))
from audit_nc15_temporal import safe_chunk, version_graph  # noqa: E402


def doc(language, version, previous, date):
    return {
        "language": language,
        "published_at": date,
        "content_sha256": version,
        "metadata": {
            "law_gov_version_id": version,
            "law_gov_previous_version_id": previous,
            "law_gov_version_family_id": "family",
            "law_gov_version_date": date,
        },
    }


def test_version_resolution_never_substitutes_another_language():
    rows = [doc("ru", "new", "old", "2022-01-01"), doc("kk", "old", None, "2021-01-01")]
    result = version_graph(rows)
    assert result["counts"]["unresolved_previous_links"] == 1
    rows.append(doc("ru", "old", None, "2021-01-01"))
    result = version_graph(rows)
    assert result["counts"]["resolved_previous_links"] == 1
    assert result["counts"]["changed_content_links"] == 1


def test_cycle_and_ambiguous_version_identity_fail_closed():
    rows = [doc("ru", "a", "b", "2022-01-01"), doc("ru", "b", "a", "2021-01-01")]
    with pytest.raises(ValueError, match="cycle"):
        version_graph(rows)
    with pytest.raises(ValueError, match="ambiguous"):
        version_graph([rows[0], rows[0]])


def test_safe_projection_excludes_annotation_roles_gold_and_fact_dates():
    chunk = {
        "chunk_id": "c",
        "document_id": "d",
        "text": "passage",
        "language": "ru",
        "metadata": {"annotation_role": "gold"},
        "gold_evidence_ids": ["x"],
        "valid_from": "2020-01-01",
    }
    assert safe_chunk(chunk) == {k: chunk[k] for k in ("chunk_id", "document_id", "text")}
