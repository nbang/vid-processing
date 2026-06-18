"""Lightweight text language detection (lingua) and language-code helpers."""

from __future__ import annotations

from typing import Optional

# ISO 639-1 -> 639-2/B used by Matroska/ffmpeg language tags.
_ISO1_TO_ISO2 = {
    "en": "eng",
    "vi": "vie",
    "ja": "jpn",
    "ko": "kor",
    "zh": "chi",
    "fr": "fre",
    "de": "ger",
    "es": "spa",
    "ru": "rus",
    "th": "tha",
}

_NAMES = {
    "en": "English",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "ru": "Russian",
    "th": "Thai",
}

_detector = None


def _get_detector():
    global _detector
    if _detector is None:
        from lingua import LanguageDetectorBuilder

        _detector = LanguageDetectorBuilder.from_all_languages().build()
    return _detector


def detect_lang(text: str) -> Optional[str]:
    """Return an ISO 639-1 code for `text`, or None if undetectable."""
    text = (text or "").strip()
    if len(text) < 2:
        return None
    try:
        lang = _get_detector().detect_language_of(text)
    except Exception:
        return None
    if lang is None:
        return None
    return lang.iso_code_639_1.name.lower()


def to_iso2(code: Optional[str]) -> Optional[str]:
    """Normalize a language tag to the 3-letter form ffmpeg/mkv expect."""
    if not code:
        return None
    code = code.lower()
    if len(code) == 3:
        return code
    return _ISO1_TO_ISO2.get(code, code)


def name_of(code: Optional[str]) -> str:
    if not code:
        return "unknown"
    return _NAMES.get(code.lower(), code)
