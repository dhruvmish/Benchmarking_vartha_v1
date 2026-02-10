"""
normalizer.py — Deterministic title normalization.

Handles:
- Unicode smart quotes and dashes → ASCII equivalents
- Lowercasing
- Punctuation removal
- Whitespace collapse
- Safe handling of None / empty / non-string inputs
"""

import re
import unicodedata
from typing import Optional


# Unicode replacements: smart quotes, em/en dashes, ellipsis, etc.
_UNICODE_MAP: dict[str, str] = {
    "\u2018": "'",   # left single quote
    "\u2019": "'",   # right single quote
    "\u201c": '"',   # left double quote
    "\u201d": '"',   # right double quote
    "\u2013": "-",   # en dash
    "\u2014": "-",   # em dash
    "\u2026": "...", # ellipsis
    "\u00a0": " ",   # non-breaking space
    "\u200b": "",    # zero-width space
    "\u200c": "",    # zero-width non-joiner
    "\u200d": "",    # zero-width joiner
    "\ufeff": "",    # BOM
}

# Precompiled regex: everything that is NOT alphanumeric or whitespace
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)

# Collapse multiple whitespace chars into one
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_title(raw: Optional[str]) -> str:
    """
    Normalize a title string for deterministic comparison.

    Returns empty string for None / empty / non-string inputs.
    """
    if not raw or not isinstance(raw, str):
        return ""

    text = raw

    # Step 1: Replace known unicode characters
    for uni_char, replacement in _UNICODE_MAP.items():
        text = text.replace(uni_char, replacement)

    # Step 2: NFKD normalization (decomposes ligatures, etc.)
    text = unicodedata.normalize("NFKD", text)

    # Step 3: Lowercase
    text = text.lower()

    # Step 4: Remove all punctuation
    text = _PUNCT_RE.sub(" ", text)

    # Step 5: Collapse whitespace and strip
    text = _MULTI_SPACE_RE.sub(" ", text).strip()

    return text
