import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path("experiments").resolve()))
from build_nc16_thesis import CHAPTERS, spoken_word_count  # noqa: E402


def test_export_explicitly_includes_abbreviations_and_excludes_auxiliary_notes():
    assert CHAPTERS[1] == "00b_abbreviations.md"
    assert "07_results.md" in CHAPTERS
    assert not any("defense" in name or "matrix" in name for name in CHAPTERS)
    assert len(set(CHAPTERS)) == len(CHAPTERS)


def test_slides_and_speech_have_same_number_of_numbered_sections():
    root = Path("docs/thesis")
    # Pandoc generates one title slide from the YAML metadata.
    slides = 1 + len(re.findall(r"^# ", (root / "defense_slides_ru.md").read_text(), re.M))
    sections = re.findall(r"\*\*Слайд (\d+)\.", (root / "defense_speech_ru.md").read_text())
    assert list(map(int, sections)) == list(range(1, slides + 1))
    assert (
        spoken_word_count(
            "**Слайд 1. Заголовок**\nТри слова здесь.\n## Если время сокращают\nне считать"
        )
        == 3
    )
