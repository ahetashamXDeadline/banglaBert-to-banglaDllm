from __future__ import annotations

import html
import re
import unicodedata
from html.parser import HTMLParser
from typing import Callable

from .normalization import get_normalizer


_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MULTI_SPACE = re.compile(r"[ \t\f\v]+")
_MANY_BLANKS = re.compile(r"\n{3,}")
_CONTROL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]")
_INVISIBLE = re.compile(r"[\ufeff\u200b\u2060\u202a-\u202e\u2066-\u2069]")
_ONLY_PAGE = re.compile(r"^\s*(?:পৃষ্ঠা\s*)?[০-৯0-9]{1,4}\s*$", re.IGNORECASE)
_ONLY_EXERCISE = re.compile(r"^\s*(?:প্রশ্ন|উত্তর|অনুশীলনী)?\s*[০-৯0-9]+[.)।:-]?\s*$")
_TIMESTAMP = re.compile(
    r"(?:প্রকাশ|আপডেট|প্রকাশিত|শেষ আপডেট).*?(?:[০-৯0-9]{1,2}[:.]?[০-৯0-9]{0,2}|am|pm)",
    re.IGNORECASE,
)
_BYLINE = re.compile(
    r"^\s*(?:নিজস্ব প্রতিবেদক|স্টাফ রিপোর্টার|বিশেষ প্রতিনিধি|প্রতিবেদক|সংবাদদাতা|লেখক)\s*[:：-]?",
    re.IGNORECASE,
)

COMMON_BOILERPLATE = (
    "আরও পড়ুন",
    "আরও পড়ুন",
    "সম্পর্কিত সংবাদ",
    "শেয়ার করুন",
    "শেয়ার করুন",
    "মন্তব্য করুন",
    "বিজ্ঞাপন",
    "ফটো:",
    "ছবি:",
    "কপিরাইট",
    "সর্বস্বত্ব সংরক্ষিত",
)

WIKI_SECTION_HEADINGS = {
    "তথ্যসূত্র",
    "বহিঃসংযোগ",
    "আরও দেখুন",
    "গ্রন্থপঞ্জি",
    "বিষয়শ্রেণী",
}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"}:
            self._skip += 1
        elif tag.lower() in {"p", "div", "br", "li", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"} and self._skip:
            self._skip -= 1
        elif tag.lower() in {"p", "div", "li", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def strip_html(value: str) -> str:
    if "<" not in value and "&" not in value:
        return value
    parser = _TextExtractor()
    try:
        parser.feed(value)
        return "".join(parser.parts)
    except Exception:
        return re.sub(r"<[^>]+>", " ", html.unescape(value))


def basic_repair(value: str) -> str:
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = _CONTROL.sub("", value)
    value = _INVISIBLE.sub("", value)
    value = unicodedata.normalize("NFKC", value)
    lines = [_MULTI_SPACE.sub(" ", line).strip() for line in value.split("\n")]
    return _MANY_BLANKS.sub("\n\n", "\n".join(lines)).strip()


def _line_is_common_boilerplate(line: str) -> bool:
    folded = line.strip().casefold()
    if not folded:
        return False
    if _URL.fullmatch(folded):
        return True
    return any(folded.startswith(item.casefold()) for item in COMMON_BOILERPLATE)


def clean_news(value: str, *, headline: str | None = None) -> str:
    kept: list[str] = []
    normalized_headline = basic_repair(headline or "")
    headline_seen = False
    for raw_line in value.split("\n"):
        line = raw_line.strip()
        if not line:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        if _line_is_common_boilerplate(line) or _TIMESTAMP.search(line) or _BYLINE.match(line):
            continue
        line = _URL.sub("", line).strip()
        if not line:
            continue
        if normalized_headline and line == normalized_headline:
            if headline_seen:
                continue
            headline_seen = True
        kept.append(line)
    body = "\n".join(kept).strip()
    if normalized_headline and not headline_seen:
        return f"{normalized_headline}\n\n{body}".strip()
    return body


def clean_nctb(value: str) -> str:
    kept: list[str] = []
    previous = None
    repeated_short = 0
    for raw_line in value.split("\n"):
        line = raw_line.strip()
        if not line:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        if _ONLY_PAGE.match(line) or _ONLY_EXERCISE.match(line):
            continue
        if len(line) < 3 and not any(ch in line for ch in "।?!"):
            continue
        if line == previous and len(line) < 120:
            repeated_short += 1
            if repeated_short >= 1:
                continue
        else:
            repeated_short = 0
        previous = line
        kept.append(line)
    return "\n".join(kept).strip()


def clean_culturax(value: str) -> str:
    lines: list[str] = []
    cut_rest = False
    for raw_line in value.split("\n"):
        line = raw_line.strip()
        if line in WIKI_SECTION_HEADINGS:
            cut_rest = True
            continue
        if cut_rest:
            continue
        if _line_is_common_boilerplate(line):
            continue
        lines.append(_URL.sub("", line).strip())
    return "\n".join(lines).strip()


def paragraph_preserving_normalize(value: str, normalizer: Callable[[str], str]) -> str:
    paragraphs = re.split(r"\n\s*\n", value)
    result: list[str] = []
    for paragraph in paragraphs:
        lines = [line.strip() for line in paragraph.split("\n") if line.strip()]
        if not lines:
            continue
        normalized = normalizer("\n".join(lines)).strip()
        if normalized:
            result.append(normalized)
    return "\n\n".join(result)


def normalize_and_clean(
    raw_text: str,
    source: str,
    *,
    normalizer_name: str,
    headline: str | None = None,
) -> str:
    value = strip_html(str(raw_text))
    value = basic_repair(value)
    if source == "news":
        value = clean_news(value, headline=headline)
    elif source == "nctb":
        value = clean_nctb(value)
    elif source == "culturax":
        value = clean_culturax(value)
    else:
        raise ValueError(f"Unknown source: {source}")
    normalizer = get_normalizer(normalizer_name)
    return paragraph_preserving_normalize(value, normalizer)
