"""Deterministic passage splitting: paragraphs, merged or split to a bounded size."""

import hashlib
import re

MAX_CHARS = 900
MIN_CHARS = 120


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def split_passages(text: str, max_chars: int = MAX_CHARS, min_chars: int = MIN_CHARS) -> list[str]:
    """Paragraphs separated by blank lines; short ones merge forward, long ones split at
    sentence ends (or hard-wrap). Identical input always yields identical passages, so an
    unchanged paragraph keeps its hash across revisions."""
    if max_chars <= min_chars:
        raise ValueError("max_chars must exceed min_chars")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalise(text)) if p.strip()]
    pieces: list[str] = []
    for paragraph in paragraphs:
        while len(paragraph) > max_chars:
            cut = max(paragraph.rfind(sep, 0, max_chars) for sep in (". ", "。", "! ", "? ", "\n"))
            cut = cut + 1 if cut >= min_chars else max_chars
            pieces.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if paragraph:
            pieces.append(paragraph)
    merged: list[str] = []
    for piece in pieces:
        if merged and len(merged[-1]) < min_chars and len(merged[-1]) + len(piece) + 2 <= max_chars:
            merged[-1] = f"{merged[-1]}\n\n{piece}"
        else:
            merged.append(piece)
    return merged
