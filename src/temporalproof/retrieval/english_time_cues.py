"""English lexical/calendar diagnostics; never selects a target or document validity."""

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser

RULE_VERSION = "en_time_cues_diagnostic_v1"
CUES = {
    "duration": (
        r"\b(?:how long|how much time|duration|latency|seconds?|minutes?|hours?|"
        r"days?|weeks?|months?|years?)\b"
    ),
    "process_timing": (
        r"\b(?:when|timestamps?|clocks?|sync(?:hroniz\w*)?|"
        r"confirm(?:ed|ation|ations)?|pending)\b"
    ),
    "rate_or_trend": r"\b(?:growth|rate|per second|per minute|tps|over time|trend\w*)\b",
    "relative_reference": (
        r"\b(?:currently|current|today|now|previously|future|legacy|recent\w*|"
        r"since|until|before|after|coming)\b"
    ),
}
COMPILED_CUES = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in CUES.items()}
POLICY = re.compile(
    r"\b(?:polic(?:y|ies)|regulations?|rules?|law|enact(?:ed|ment)?|effective|come into force)\b",
    re.IGNORECASE,
)
MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}
MONTHS.update({name[:3]: value for name, value in list(MONTHS.items())})
MONTHS["sept"] = 9
MONTH_NAMES = "|".join(sorted(MONTHS, key=lambda name: (-len(name), name)))
DATE_FORMATS = (
    ("iso", re.compile(r"(?<!\d)(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})(?!\d)")),
    (
        "named",
        re.compile(
            rf"\b(?P<month_name>{MONTH_NAMES})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
            r"(?:\s*,?\s*(?P<year>\d{4}))?\b",
            re.IGNORECASE,
        ),
    ),
    ("ambiguous", re.compile(r"(?<!\d)\d{1,2}/\d{1,2}/\d{4}(?!\d)")),
)
YEAR_ONLY = re.compile(r"(?<!\w)(?:19|20)\d{2}(?!\w)")


class _VisibleText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1
        self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.hidden:
            self.hidden -= 1
        self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def visible_text(text: str) -> str:
    parser = _VisibleText()
    parser.feed(text)
    parser.close()
    return " ".join(unicodedata.normalize("NFKC", "".join(parser.parts)).split())


@dataclass(frozen=True)
class EnglishTimeCues:
    cue_families: tuple[str, ...]
    explicit_day_count: int
    distinct_explicit_day_count: int
    yearless_day_count: int
    standalone_year_count: int
    ambiguous_numeric_count: int
    invalid_calendar_count: int
    policy_context_day_count: int

    @property
    def has_calendar_mention(self) -> bool:
        return bool(
            self.explicit_day_count
            or self.yearless_day_count
            or self.standalone_year_count
            or self.ambiguous_numeric_count
            or self.invalid_calendar_count
        )

    @property
    def has_temporal_cue(self) -> bool:
        return bool(self.cue_families) or self.has_calendar_mention


def english_time_cues(text: str) -> EnglishTimeCues:
    """Use text only; cues/co-occurrences are not gold intent or start-date labels."""
    text = visible_text(text)
    occupied: list[tuple[int, int]] = []
    explicit, yearless, ambiguous, invalid, policy = 0, 0, 0, 0, 0
    days = set()
    for kind, pattern in DATE_FORMATS:
        for mention in pattern.finditer(text):
            left, right = mention.span()
            if any(left < end and start < right for start, end in occupied):
                continue
            occupied.append((left, right))
            if kind == "ambiguous":
                ambiguous += 1
                continue
            fields = mention.groupdict()
            month = (
                MONTHS[fields["month_name"].casefold()] if kind == "named" else int(fields["month"])
            )
            year = int(fields["year"]) if fields.get("year") else None
            try:
                day = date(year if year is not None else 2000, month, int(fields["day"]))
            except ValueError:
                invalid += 1
                continue
            if year is None:
                yearless += 1
                continue
            explicit += 1
            days.add(day)
            before = re.split(r"[.!?;]", text[max(0, left - 120) : left])[-1]
            after = re.split(r"[.!?;]", text[right : right + 120])[0]
            policy += bool(POLICY.search(before + " " + after))
    years = sum(
        not any(m.start() < end and start < m.end() for start, end in occupied)
        for m in YEAR_ONLY.finditer(text)
    )
    return EnglishTimeCues(
        tuple(name for name, pattern in COMPILED_CUES.items() if pattern.search(text)),
        explicit,
        len(days),
        yearless,
        years,
        ambiguous,
        invalid,
        policy,
    )
