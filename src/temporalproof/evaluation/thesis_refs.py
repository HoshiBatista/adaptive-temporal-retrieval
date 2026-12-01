"""REF: keep the thesis bibliography numbered in order of first citation (GOST R 7.0.5).

`check` lists problems: uncited entries, citations of missing entries, and entries whose
number differs from their order of first citation. `renumber` rewrites the chapters and
`bibliography.md` into that order in place; it was run once (2026-12-01) and is kept so the
transformation is reproducible after later edits.
"""

import argparse
import re
from collections.abc import Sequence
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
)
EXTRA = ("defense_qa_ru.md",)  # cites thesis numbers; renumbered, not used for order
BIBLIOGRAPHY = "bibliography.md"
CITATION = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")
ENTRY = re.compile(r"^(\d+)\. ")


def expand(body: str) -> list[int]:
    numbers = []
    for part in body.split(","):
        bounds = [int(x) for x in re.split(r"[–-]", part.strip())]
        numbers += list(range(bounds[0], bounds[-1] + 1))
    return numbers


def compress(numbers: Sequence[int]) -> str:
    numbers = sorted(set(numbers))
    runs: list[list[int]] = []
    for n in numbers:
        if runs and n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    return ", ".join(f"{r[0]}–{r[-1]}" if len(r) >= 3 else ", ".join(map(str, r)) for r in runs)


def citations(text: str, known: set[int]) -> list[list[int]]:
    found = []
    for match in CITATION.finditer(text):
        numbers = expand(match.group(1))
        if all(n in known for n in numbers):
            found.append(numbers)
    return found


def entries(text: str) -> dict[int, str]:
    out: dict[int, list[str]] = {}
    current = None
    for line in text.splitlines():
        match = ENTRY.match(line)
        if match:
            current = int(match.group(1))
            out[current] = [line[match.end() :]]
        elif current is not None and line[:1] == " " and line.strip():
            out[current].append(line.strip())
        else:
            current = None
    return {n: " ".join(parts) for n, parts in out.items()}


def first_order(thesis: Path, known: set[int]) -> list[int]:
    order: list[int] = []
    for chapter in CHAPTERS:
        for numbers in citations((thesis / chapter).read_text(), known):
            order += [n for n in numbers if n not in order]
    return order


def check(thesis: Path = THESIS) -> list[str]:
    bib = entries((thesis / BIBLIOGRAPHY).read_text())
    order = first_order(thesis, set(bib))
    problems = [f"entry {n} is never cited" for n in sorted(set(bib) - set(order))]
    for chapter in CHAPTERS:
        for match in CITATION.finditer((thesis / chapter).read_text()):
            missing = [n for n in expand(match.group(1)) if n not in bib]
            if missing and len(missing) < len(expand(match.group(1))):
                problems.append(f"{chapter}: [{match.group(1)}] cites missing {missing}")
    if order != sorted(order):
        problems.append("entries are not numbered in order of first citation")
    return problems


def wrap(number: int, text: str, width: int = 92) -> list[str]:
    words, lines, line = text.split(), [], f"{number}."
    for word in words:
        if len(line) + 1 + len(word) > width:
            lines.append(line)
            line = "   " + " " * (len(str(number)) - 1)
        line += " " + word if line.strip() else word
    return [*lines, line]


def renumber(thesis: Path = THESIS) -> dict[int, int]:
    bib = entries((thesis / BIBLIOGRAPHY).read_text())
    mapping = {old: new for new, old in enumerate(first_order(thesis, set(bib)), start=1)}
    if len(mapping) != len(bib):
        raise SystemExit("refusing: some entries are uncited")

    def replace(match: re.Match) -> str:
        numbers = expand(match.group(1))
        if not all(n in mapping for n in numbers):
            return match.group(0)
        return f"[{compress(mapping[n] for n in numbers)}]"

    for name in (*CHAPTERS, *EXTRA):
        path = thesis / name
        path.write_text(CITATION.sub(replace, path.read_text()))
    lines = [
        "# Список литературы",
        "",
        "> Источники пронумерованы в порядке первого упоминания в тексте. Все позиции сверены с",
        "> первоисточниками 01.12.2026 (ACL Anthology, ACM, dblp, arXiv, издательства). Перед",
        "> сдачей оформить по ГОСТ Р 7.0.100–2018 и проставить DOI статей ACL Anthology со",
        "> страниц статей (формат 10.18653/v1/…).",
        "",
    ]
    for old, new in sorted(mapping.items(), key=lambda item: item[1]):
        lines += wrap(new, bib[old])
    (thesis / BIBLIOGRAPHY).write_text("\n".join(lines) + "\n")
    return mapping


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renumber", action="store_true", help="rewrite files in place")
    args = parser.parse_args(argv)
    if args.renumber:
        mapping = renumber()
        print(", ".join(f"{old}→{new}" for old, new in sorted(mapping.items())))
    problems = check()
    for problem in problems:
        print("PROBLEM", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
