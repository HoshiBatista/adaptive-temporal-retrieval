"""XREF: structural checks of the thesis text (GOST 7.32-style captions and references).

- every Markdown table has a caption line `Таблица N.M — …` right above it, numbered
  consecutively within its chapter (`А.1`, `Б.1` in appendices);
- every figure is `![Рисунок N.M — …](…)` followed by an italic caption with the same number,
  numbered consecutively within its chapter;
- every reference to a section (`раздел 6.4`, `разделы 6.4 и 6.9`), chapter (`глава 3`),
  appendix (`приложение Б`), table (`таблица 6.2`, `табл. 6.2`) or figure (`рисунок 6.1`,
  `рис. 6.1`) points to something that exists.
"""

import argparse
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

THESIS = Path("docs/thesis")
CHAPTERS = (
    "01_introduction.md",
    "02_review.md",
    "03_data_methodology.md",
    "04_diagnosis.md",
    "05_method.md",
    "06_implementation.md",
    "07_results.md",
    "08_conclusion.md",
    "appendix_a_experiment_log.md",
    "appendix_b_reproduction.md",
)
NUM = r"(?:\d+|[А-Я])(?:\.\d+)*"
HEADING = re.compile(rf"^(#{{1,4}}) (?:Глава (\d+)\.|Приложение ([А-Я])\.|({NUM})\.)")
TABLE_CAPTION = re.compile(rf"^Таблица ({NUM}) — \S")
FIGURE = re.compile(rf"^!\[Рисунок ({NUM}) — [^\]]+\]\([^)]+\)")
FIGURE_CAPTION = re.compile(rf"^\*Рисунок ({NUM}) — ")
LIST = rf"{NUM}(?:\s*(?:,|и|–|-)\s*{NUM})*"
REFERENCES = {
    "section": re.compile(rf"(?:\bраздел[а-я]*|§)\s*({LIST})"),
    "chapter": re.compile(rf"\bглав[а-я]*\s+({LIST})"),
    "appendix": re.compile(r"\bприложени[а-я]*\s+([А-Я])\b"),
    "table": re.compile(rf"\b(?:таблиц[а-я]*|табл\.)\s+({LIST})"),
    "figure": re.compile(rf"\b(?:рисун[а-я]*|рис\.)\s+({LIST})"),
}


@dataclass
class Structure:
    sections: set[str] = field(default_factory=set)
    chapters: set[str] = field(default_factory=set)
    appendices: set[str] = field(default_factory=set)
    tables: dict[str, str] = field(default_factory=dict)  # number -> file
    figures: dict[str, str] = field(default_factory=dict)


def is_table_start(lines: list[str], i: int) -> bool:
    return (
        lines[i].startswith("|")
        and (i == 0 or not lines[i - 1].startswith("|"))
        and i + 1 < len(lines)
        and re.match(r"^\|\s*:?-{3}", lines[i + 1]) is not None
    )


def scan(thesis: Path = THESIS) -> tuple[Structure, list[str]]:
    structure, problems = Structure(), []
    for name in CHAPTERS:
        lines = (thesis / name).read_text().splitlines()
        chapter, tables, figures, fence = None, 0, 0, False
        for i, line in enumerate(lines):
            if line.startswith("```"):
                fence = not fence
            if fence:
                continue
            heading = HEADING.match(line)
            if heading:
                if heading.group(2) or heading.group(3):
                    chapter = heading.group(2) or heading.group(3)
                    (structure.chapters if heading.group(2) else structure.appendices).add(chapter)
                    tables = figures = 0
                else:
                    structure.sections.add(heading.group(4))
            if is_table_start(lines, i):
                above = next((lines[j] for j in range(i - 1, -1, -1) if lines[j].strip()), "")
                caption = TABLE_CAPTION.match(above)
                if chapter is None:
                    problems.append(f"{name}:{i + 1}: table outside a numbered chapter")
                elif not caption:
                    problems.append(f"{name}:{i + 1}: table without a caption line above it")
                else:
                    tables += 1
                    expected = f"{chapter}.{tables}"
                    if caption.group(1) != expected:
                        problems.append(
                            f"{name}:{i + 1}: caption {caption.group(1)}, expected {expected}"
                        )
                    structure.tables[caption.group(1)] = name
            figure = FIGURE.match(line)
            if figure:
                figures += 1
                expected = f"{chapter}.{figures}"
                if figure.group(1) != expected:
                    problems.append(
                        f"{name}:{i + 1}: figure {figure.group(1)}, expected {expected}"
                    )
                below = next((lines[j] for j in range(i + 1, len(lines)) if lines[j].strip()), "")
                caption = FIGURE_CAPTION.match(below)
                if not caption or caption.group(1) != figure.group(1):
                    problems.append(f"{name}:{i + 1}: figure {figure.group(1)} lacks its caption")
                structure.figures[figure.group(1)] = name
    return structure, problems


def numbers(listing: str) -> list[str]:
    out = []
    for part in re.split(r"\s*(?:,|и)\s*", listing):
        bounds = re.split(r"\s*[–-]\s*", part.strip())
        if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
            out += [str(n) for n in range(int(bounds[0]), int(bounds[1]) + 1)]
        else:
            out += [b for b in bounds if b]
    return out


def check(thesis: Path = THESIS) -> list[str]:
    structure, problems = scan(thesis)
    targets = {
        "section": lambda n: n in structure.sections or n in structure.chapters,
        "chapter": lambda n: n in structure.chapters,
        "appendix": lambda n: n in structure.appendices,
        "table": lambda n: n in structure.tables,
        "figure": lambda n: n in structure.figures,
    }
    for name in CHAPTERS:
        text = (thesis / name).read_text()
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        for kind, pattern in REFERENCES.items():
            for match in pattern.finditer(text):
                for n in numbers(match.group(1)):
                    if not targets[kind](n):
                        line = text[: match.start()].count("\n") + 1
                        problems.append(f"{name}:{line}: {kind} {n} does not exist")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    problems = check()
    for problem in problems:
        print("PROBLEM", problem)
    structure, _ = scan()
    print(
        f"{len(structure.sections)} sections, {len(structure.tables)} captioned tables, "
        f"{len(structure.figures)} figures; {len(problems)} problems"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
