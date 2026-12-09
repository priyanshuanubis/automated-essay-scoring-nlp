"""Text cleaning and normalization utilities for Automated Essay Scoring."""

from __future__ import annotations

import re

_NON_BREAKING_SPACES = re.compile(r"[\u00a0\u200b\u200c\u200d\ufeff]+")
_SMART_DOUBLE_QUOTES = re.compile(r"[\u201c\u201d\u201e\u201f\u00ab\u00bb]")
_SMART_SINGLE_QUOTES = re.compile(r"[\u2018\u2019\u201a\u201b]")
_DASHES = re.compile(r"[\u2013\u2014\u2015]")
_MULTI_NEWLINES = re.compile(r"\n{3,}")
_HORIZONTAL_SPACE = re.compile(r"[ \t]+")
_ALL_WHITESPACE = re.compile(r"\s+")


def normalize_unicode_punctuation(text: str) -> str:
    """Normalize non-breaking spaces, smart quotes, and unicode dashes."""
    cleaned = _NON_BREAKING_SPACES.sub(" ", text)
    cleaned = _SMART_DOUBLE_QUOTES.sub('"', cleaned)
    cleaned = _SMART_SINGLE_QUOTES.sub("'", cleaned)
    cleaned = _DASHES.sub("-", cleaned)
    return cleaned


def clean_text_preserve_paragraphs(text: str) -> str:
    """Clean text while preserving paragraph breaks for structural features."""
    cleaned = normalize_unicode_punctuation(str(text))
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _HORIZONTAL_SPACE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINES.sub("\n\n", cleaned)
    return cleaned.strip()


def clean_text_flat(text: str) -> str:
    """Clean text into single-space-delimited string for TF-IDF vectorization."""
    cleaned = normalize_unicode_punctuation(str(text))
    cleaned = _ALL_WHITESPACE.sub(" ", cleaned)
    return cleaned.strip()
