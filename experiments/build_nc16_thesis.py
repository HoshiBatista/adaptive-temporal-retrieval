"""Explicit-order Pandoc draft export; no hidden downloads or university-template claims."""

import argparse
import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

THESIS = Path("docs/thesis")
CHAPTERS = (
    "00_abstract.md",
    "00b_abbreviations.md",
    "01_introduction.md",
    "02_review.md",
    "03_data_methodology.md",
    "04_diagnosis.md",
    "05_method.md",
    "06_implementation.md",
    "07_results.md",
    "08_conclusion.md",
    "bibliography.md",
    "appendix_a_experiment_log.md",
    "appendix_b_reproduction.md",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spoken_word_count(text):
    text = text.split("## Если время сокращают", 1)[0]
    text = re.sub(r"\*\*Слайд[^\n]*", "", text)
    text = re.sub(r"\[[^]]*\]", "", text)
    return len(re.findall(r"[\w]+(?:[–−.,][\w]+)*", text, flags=re.UNICODE))


def validate_office(path, kind):
    with zipfile.ZipFile(path) as archive:
        if kind == "docx":
            root = ET.fromstring(archive.read("word/document.xml"))
            text = " ".join(root.itertext())
            missing = [
                title
                for title in ("Аннотация", "Введение", "Заключение", "Приложение")
                if title not in text
            ]
            if missing:
                raise ValueError("required thesis content absent from DOCX")
            return {
                "paragraphs": len(root.findall(".//{*}p")),
                "tables": len(root.findall(".//{*}tbl")),
                "media_files": len([n for n in archive.namelist() if n.startswith("word/media/")]),
            }
        slides = [n for n in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)]
        for name in slides:
            ET.fromstring(archive.read(name))
        if len(slides) < 10:
            raise ValueError("slide export incomplete")
        return {"slides": len(slides)}


def build(pandoc, output):
    if output.exists():
        raise ValueError("choose a new export directory; existing drafts are preserved")
    version = subprocess.check_output([str(pandoc), "--version"], text=True).splitlines()[0]
    source_paths = [THESIS / n for n in CHAPTERS]
    if any(not p.is_file() for p in source_paths):
        raise ValueError("explicit chapter set incomplete")
    images = []
    for path in source_paths + [THESIS / "defense_slides_ru.md"]:
        for target in re.findall(r"!\[[^]]*\]\(([^)]+)\)", path.read_text()):
            if "://" in target:
                raise ValueError("remote image downloads forbidden during export")
            image = path.parent / target
            if not image.is_file():
                raise ValueError("local figure missing")
            images.append(image)
    output.mkdir(parents=True)
    common = [str(pandoc), "--from=markdown", f"--resource-path={THESIS}", "--metadata=lang:ru-RU"]
    book = [str(p) for p in source_paths]
    outputs = {
        "thesis.docx": "docx",
        "thesis.html": "html5",
        "defense.pptx": "pptx",
        "defense.html": "dzslides",
    }
    for name, format_name in outputs.items():
        slide = name.startswith("defense")
        command = common + ([str(THESIS / "defense_slides_ru.md")] if slide else book)
        command += [f"--to={format_name}", "--standalone", f"--output={output / name}"]
        if not slide:
            command += [
                "--toc",
                "--toc-depth=2",
                "--metadata=title:TemporalProof — черновик диплома",
            ]
        if name.endswith(".html"):
            command += ["--embed-resources", "--mathml"]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=90)
        (output / (name + ".log")).write_text(completed.stderr)
        if completed.returncode:
            raise RuntimeError(f"Pandoc failed for {name}; see preserved export log")
    checks = {
        "docx": validate_office(output / "thesis.docx", "docx"),
        "pptx": validate_office(output / "defense.pptx", "pptx"),
    }
    for name in ("thesis.html", "defense.html"):
        text = (output / name).read_text()
        if re.search(r'<(?:script|img|link)\b[^>]*(?:src|href)=["\']https?://', text):
            raise ValueError("export requires remote assets")
    words = spoken_word_count((THESIS / "defense_speech_ru.md").read_text())
    manifest = {
        "pandoc": version,
        "pandoc_sha256": sha(pandoc),
        "builder_sha256": sha(Path(__file__)),
        "source_sha256": {
            str(p): sha(p)
            for p in source_paths
            + images
            + [
                THESIS / "defense_slides_ru.md",
                THESIS / "defense_speech_ru.md",
                THESIS / "defense_demo_ru.md",
            ]
        },
        "chapter_order": list(CHAPTERS),
        "outputs_sha256": {n: sha(output / n) for n in outputs},
        "checks": checks,
        "speech_words_estimate": words,
        "speech_minutes_at_110_to_130_wpm": [round(words / 130, 2), round(words / 110, 2)],
        "actual_spoken_rehearsal_measured": False,
        "university_template_applied": False,
        "final_pagination_verified": False,
        "pdf_built": False,
        "warning": "Structural checks only; visual layout and defense readiness need review.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(output), "checks": checks, "speech_words": words}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pandoc", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        manifest = json.loads((args.output / "manifest.json").read_text())
        if manifest["builder_sha256"] != sha(Path(__file__)):
            raise ValueError("builder changed since export")
        for path, digest in manifest["source_sha256"].items():
            if sha(Path(path)) != digest:
                raise ValueError("export source drift")
        for name, digest in manifest["outputs_sha256"].items():
            if sha(args.output / name) != digest:
                raise ValueError("export output drift")
        if (
            validate_office(args.output / "thesis.docx", "docx") != manifest["checks"]["docx"]
            or validate_office(args.output / "defense.pptx", "pptx") != manifest["checks"]["pptx"]
        ):
            raise ValueError("Office structural replay mismatch")
        print("Thesis/deck source, output and Office structure replay passed")
    else:
        if args.pandoc is None:
            parser.error("explicit local --pandoc required; no automatic download")
        build(args.pandoc, args.output)


if __name__ == "__main__":
    main()
