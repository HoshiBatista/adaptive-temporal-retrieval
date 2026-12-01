from temporalproof.evaluation import thesis_xrefs
from temporalproof.evaluation.thesis_xrefs import check, numbers

GOOD = """# Глава 6. Результаты

## 6.1. Первый

Как показано в разделах 6.1 и 6.2, а также в таблице 6.1 и на рисунке 6.1 (глава 6).

Таблица 6.1 — Пример

| a | b |
|---|---|
| 1 | 2 |

## 6.2. Второй

![Рисунок 6.1 — Схема](figures/x.png)

*Рисунок 6.1 — Схема с пояснением.*

Таблица 6.2 — Ещё пример

| c |
|---|
| 3 |
"""


def write(tmp_path, monkeypatch, text):
    (tmp_path / "ch.md").write_text(text)
    monkeypatch.setattr(thesis_xrefs, "CHAPTERS", ("ch.md",))
    return check(tmp_path)


def test_reference_lists_expand():
    assert numbers("6.4, 6.9 и 6.11") == ["6.4", "6.9", "6.11"]
    assert numbers("3–5") == ["3", "4", "5"]


def test_well_formed_chapter_passes(tmp_path, monkeypatch):
    assert write(tmp_path, monkeypatch, GOOD) == []


def test_missing_caption_wrong_number_and_dangling_references(tmp_path, monkeypatch):
    broken = (
        GOOD.replace("Таблица 6.2 — Ещё пример", "Ещё пример")
        .replace("Таблица 6.1 — Пример", "Таблица 6.3 — Пример")
        .replace("разделах 6.1 и 6.2", "разделах 6.1 и 6.7")
        .replace("*Рисунок 6.1 — Схема с пояснением.*", "Пояснение без подписи.")
    )
    problems = "\n".join(write(tmp_path, monkeypatch, broken))
    assert "without a caption" in problems
    assert "caption 6.3, expected 6.1" in problems
    assert "section 6.7 does not exist" in problems
    assert "lacks its caption" in problems
    assert "table 6.1 does not exist" in problems


def test_committed_thesis_has_consistent_structure():
    assert check() == []
