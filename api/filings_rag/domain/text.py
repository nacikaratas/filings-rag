"""Language-aware text helpers shared by chunking, the offline embedder, reranking and citation checks.

Turkish needs two special cases that plain str.lower() gets wrong: dotted/dotless I (I -> ı, İ -> i) and heavy
suffixing ("gelir", "gelirleri", "gelirlerindeki"). A fixed-length prefix is a crude but language-agnostic stem that
works for both Turkish and English and needs no dictionary.
"""

from __future__ import annotations

import re
from typing import Literal

Language = Literal["turkish", "english"]

STEM_LENGTH = 5
MIN_NUMBER_DIGITS = 2

_WORD = re.compile(r"[^\W_]+(?:[.,][0-9]+)*", re.UNICODE)
_APOSTROPHE_SUFFIX = re.compile(r"(?<=\w)['’]\w+")  # Ledgerline'ın -> Ledgerline, TL'ye -> TL, company's -> company
_NUMBER = re.compile(r"\d[\d.,]*\d|\d")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9%£€$'\"(])")

TURKISH_STOPWORDS = frozenset(
    [
        "ve",
        "veya",
        "ile",
        "bir",
        "bu",
        "şu",
        "o",
        "da",
        "de",
        "ki",
        "mi",
        "mı",
        "mu",
        "mü",
        "için",
        "gibi",
        "kadar",
        "olarak",
        "olan",
        "oldu",
        "olmuştur",
        "ise",
        "ne",
        "nedir",
        "nasıl",
        "hangi",
        "kaç",
        "ne",
        "kadar",
        "daha",
        "en",
        "çok",
        "az",
        "her",
        "tüm",
        "göre",
        "içinde",
        "yılı",
        "yılında",
        "yıl",
        "sonu",
        "sonunda",
        "ait",
        "değil",
        "var",
        "yok",
        "vardı",
        "yoktu",
        "ancak",
        "hem",
        "ya",
        "neydi",
        "nelerdir",
        "ediyordu",
        "edildi",
        "olmuştu",
    ]
)
ENGLISH_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "by",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "what",
        "which",
        "who",
        "whom",
        "how",
        "much",
        "many",
        "did",
        "does",
        "do",
        "has",
        "have",
        "had",
        "will",
        "would",
        "should",
        "can",
        "could",
        "than",
        "then",
        "there",
        "their",
        "our",
        "we",
        "you",
        "they",
        "he",
        "she",
        "not",
        "no",
        "into",
        "over",
        "under",
        "about",
        "per",
        "during",
        "year",
        "after",
        "before",
        "since",
        "now",
        "between",
    ]
)
STOPWORDS = TURKISH_STOPWORDS | ENGLISH_STOPWORDS
_TURKISH_LETTERS = frozenset("çğışöüÇĞİŞÖÜ")


def fold(text: str) -> str:
    """Case-fold with Turkish I rules, so 'İSTANBUL' and 'istanbul' compare equal and 'IŞIK' becomes 'ışık'."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def words(text: str) -> list[str]:
    """Folded word tokens; numbers keep their inner separators ('18,4', '4.820,5'); apostrophe suffixes dropped."""
    return _WORD.findall(fold(_APOSTROPHE_SUFFIX.sub("", text)))


def stem(token: str) -> str:
    return token if len(token) <= STEM_LENGTH or token[0].isdigit() else token[:STEM_LENGTH]


def content_stems(text: str) -> list[str]:
    """Stems of the meaningful words (stopwords and single characters dropped), in order, duplicates kept."""
    return [stem(w) for w in words(text) if w not in STOPWORDS and len(w) > 1]


def detect_language(text: str) -> Language:
    tokens = words(text)
    turkish = sum(1 for t in tokens if t in TURKISH_STOPWORDS) + 2 * sum(1 for c in text if c in _TURKISH_LETTERS)
    english = sum(1 for t in tokens if t in ENGLISH_STOPWORDS)
    return "turkish" if turkish > english else "english"


def number_key(token: str) -> str:
    """'4.820,5' (TR), '4,820.5' (EN) and '4820.5' all map to '48205': separators differ by locale, digits do not."""
    return re.sub(r"\D", "", token)


def numbers(text: str) -> set[str]:
    """Digit keys of the numbers in a text, ignoring single digits (list markers, '1.' headings) as too ambiguous."""
    keys = {number_key(m) for m in _NUMBER.findall(text)}
    return {k for k in keys if len(k) >= MIN_NUMBER_DIGITS}


# "Ltd. Şti.", "A.Ş. Genel Kurulu", "Inc. The": a full stop after these does not end a sentence
ABBREVIATIONS = frozenset(
    [
        "ltd",
        "şti",
        "a.ş",
        "inc",
        "co",
        "corp",
        "plc",
        "no",
        "nr",
        "vb",
        "vs",
        "dr",
        "mr",
        "mrs",
        "ms",
        "st",
        "sp",
        "tic",
        "san",
    ]
)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the sentences in `text` (abbreviation-aware)."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        before = text[start : match.start()]
        last_word = before.rsplit(None, 1)[-1].rstrip(".") if before.strip() else ""
        if fold(last_word) in ABBREVIATIONS:
            continue
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def sentences(text: str) -> list[str]:
    flat = " ".join(text.split())
    return [flat[s:e].strip() for s, e in sentence_spans(flat)]


def years(text: str) -> set[str]:
    return set(_YEAR.findall(text))


def count_tokens(text: str) -> int:
    """Whitespace word count: a model-independent size measure for chunking budgets."""
    return len(text.split())
