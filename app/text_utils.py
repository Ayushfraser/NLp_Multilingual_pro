"""Preprocessing, script/language detection and sentence utilities."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

# Latin punctuation needs following whitespace (so "3.14" is not split).
# Devanagari danda, Arabic, CJK and similar stops don't need spaces.
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=[।॥።؟！？。])\s*|\n+")
PUNCT = " \t\r\n.,;:!?\"'()[]{}<>«»“”‘’।॥።؟！？。、-–—/\\|"
NO_SPACE_SCRIPTS = {"CJK", "Thai"}

STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be", "to",
    "of", "in", "on", "for", "with", "as", "at", "by", "it", "this", "that", "from",
    "we", "you", "they", "he", "she", "not", "have", "has", "had", "do", "does",
    "so", "if", "then", "than",
})

SCRIPT_RANGES = {
    "Devanagari": (0x0900, 0x097F),  # Hindi, Marathi, Sanskrit
    "Arabic": (0x0600, 0x06FF),
    "Cyrillic": (0x0400, 0x04FF),
    "Greek": (0x0370, 0x03FF),
    "Thai": (0x0E00, 0x0E7F),
    "Hangul": (0xAC00, 0xD7AF),
    "CJK": (0x4E00, 0x9FFF),
    "Latin": (0x0041, 0x024F),
}
SCRIPT_TO_LANG = {
    "Devanagari": "hi", "Arabic": "ar", "Cyrillic": "ru", "Greek": "el",
    "Thai": "th", "Hangul": "ko", "CJK": "zh", "Latin": "en",
}

# Output languages offered in the UI (must have a translation route in models.py).
LANGUAGES = {
    "en": "English", "hi": "Hindi", "fr": "French", "de": "German",
    "es": "Spanish", "ar": "Arabic", "ru": "Russian", "zh": "Chinese",
}


def preprocess(text: str) -> str:
    """Normalise Unicode, repair PDF line breaks, drop page numbers and repeated headers."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join hyphenated line breaks

    lines = [re.sub(r"[ \t\f\v]+", " ", ln).strip() for ln in text.split("\n")]
    counts = Counter(ln for ln in lines if ln)
    cleaned = []
    for ln in lines:
        if re.fullmatch(r"(page\s*)?\d+(\s*(of|/)\s*\d+)?", ln, re.I):
            continue  # page numbers
        if counts[ln] >= 3 and len(ln) < 80 and not re.search(r"[.!?।:]$", ln):
            continue  # repeated running headers / footers
        cleaned.append(ln)

    blocks = re.split(r"\n\s*\n", "\n".join(cleaned))
    paragraphs = [re.sub(r"\s*\n\s*", " ", b).strip() for b in blocks]
    return "\n\n".join(p for p in paragraphs if p)


def detect_script(text: str) -> str:
    counts: Counter[str] = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        for name, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[name] += 1
                break
    return counts.most_common(1)[0][0] if counts else "Unknown"


def detect_language(text: str) -> dict:
    """Script-based detection, refined by langdetect when it is installed."""
    script = detect_script(text)
    code, confidence = SCRIPT_TO_LANG.get(script, "en"), 0.6
    try:
        from langdetect import DetectorFactory, detect_langs
        DetectorFactory.seed = 0  # deterministic results
        best = detect_langs(text[:5000])[0]
        code, confidence = best.lang.split("-")[0], round(best.prob, 2)
    except Exception:
        pass
    return {"code": code, "script": script, "confidence": confidence}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_SPLIT.split(text) if s and s.strip()]


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in text.split():
        word = raw.strip(PUNCT).lower()
        if len(word) > 1 and word not in STOPWORDS:
            tokens.append(word)
    return tokens


def top_keywords(text: str, k: int = 8) -> list[str]:
    return [w for w, _ in Counter(tokenize(text)).most_common(k)]


def join_sentences(sentences: list[str], script: str = "Latin") -> str:
    return ("" if script in NO_SPACE_SCRIPTS else " ").join(sentences)