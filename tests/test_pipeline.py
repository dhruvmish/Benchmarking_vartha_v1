#!/usr/bin/env python3
"""
test_pipeline.py — Unit tests for the benchmarking pipeline.

Run:  python -m pytest tests/test_pipeline.py -v
  or: python tests/test_pipeline.py
"""

import json
import sys
import tempfile
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.normalizer import normalize_title
from core.loader import load_json
from core.matcher import match_articles
from core.metrics import compute_metrics
from core.taxonomy import classify_false_positive, classify_false_negative


# ═══════════════════════════════════════════════════════════════
# Normalizer tests
# ═══════════════════════════════════════════════════════════════

def test_normalize_basic():
    assert normalize_title("Hello World") == "hello world"

def test_normalize_punctuation():
    result = normalize_title("India's GDP — up 7%!")
    # Apostrophe becomes a space after punctuation removal, then collapses
    assert result == "india s gdp up 7"

def test_normalize_unicode_quotes():
    result = normalize_title("\u201cBreaking\u201d News\u2019s")
    # Smart quotes → ASCII quotes → removed as punctuation
    assert result == "breaking news s"

def test_normalize_whitespace_collapse():
    assert normalize_title("  too   many    spaces  ") == "too many spaces"

def test_normalize_none():
    assert normalize_title(None) == ""

def test_normalize_empty():
    assert normalize_title("") == ""

def test_normalize_non_string():
    assert normalize_title(12345) == ""


# ═══════════════════════════════════════════════════════════════
# Loader tests
# ═══════════════════════════════════════════════════════════════

def _write_tmp_json(data) -> str:
    """Write data to a temp JSON file, return path."""
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(data, f, ensure_ascii=False)
    f.close()
    return f.name

def test_loader_valid():
    data = [
        {"event_title": "Test", "topic": "t", "country": "IN", "summary": "s"},
    ]
    result = load_json(_write_tmp_json(data))
    assert len(result) == 1
    assert result[0]["event_title"] == "Test"

def test_loader_strips_optional_fields():
    data = [
        {"event_title": "T", "topic": "t", "country": "IN", "summary": "s",
         "explanation": "should be removed", "pyq": "gone"},
    ]
    result = load_json(_write_tmp_json(data))
    assert "explanation" not in result[0]
    assert "pyq" not in result[0]

def test_loader_missing_fields_get_defaults():
    data = [{"event_title": "Only title"}]
    result = load_json(_write_tmp_json(data))
    assert result[0]["topic"] == ""
    assert result[0]["country"] == ""
    assert result[0]["summary"] == ""

def test_loader_unwraps_dict():
    data = {"articles": [{"event_title": "A", "topic": "", "country": "", "summary": ""}]}
    result = load_json(_write_tmp_json(data))
    assert len(result) == 1

def test_loader_malformed_json():
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    f.write("{invalid json")
    f.close()
    result = load_json(f.name)
    assert result == []


# ═══════════════════════════════════════════════════════════════
# Matcher tests
# ═══════════════════════════════════════════════════════════════

def _art(title: str) -> dict:
    return {"event_title": title, "topic": "", "country": "", "summary": ""}

def test_exact_match():
    gt = [_art("India launches satellite")]
    cand = [_art("India launches satellite")]
    r = match_articles(gt, cand)
    assert len(r.matched) == 1
    assert len(r.false_positives) == 0
    assert len(r.false_negatives) == 0

def test_substring_match_candidate_shorter():
    gt = [_art("India launches new satellite program for rural areas")]
    cand = [_art("India launches new satellite program")]
    r = match_articles(gt, cand)
    assert len(r.matched) == 1

def test_substring_match_gt_shorter():
    gt = [_art("Budget 2025")]
    cand = [_art("Union Budget 2025 highlights and key takeaways")]
    r = match_articles(gt, cand)
    assert len(r.matched) == 1

def test_no_match():
    gt = [_art("Cricket World Cup finals")]
    cand = [_art("New education policy announced")]
    r = match_articles(gt, cand)
    assert len(r.matched) == 0
    assert len(r.false_positives) == 1
    assert len(r.false_negatives) == 1

def test_empty_titles_skip():
    gt = [_art(""), _art("Real article")]
    cand = [_art(""), _art("Real article")]
    r = match_articles(gt, cand)
    assert len(r.matched) == 1  # only "Real article" matches
    assert len(r.false_positives) == 1  # empty candidate
    assert len(r.false_negatives) == 1  # empty GT

def test_one_to_one_enforcement():
    """Two candidates can't match the same GT article."""
    gt = [_art("India budget")]
    cand = [_art("India budget"), _art("India budget highlights")]
    r = match_articles(gt, cand)
    assert len(r.matched) == 1
    assert len(r.false_positives) == 1

def test_greedy_picks_best_overlap():
    """If two GT articles could match a candidate, the tighter one wins."""
    gt = [_art("PM Modi"), _art("PM Modi visits France for bilateral talks")]
    cand = [_art("PM Modi visits France")]
    r = match_articles(gt, cand)
    assert len(r.matched) == 1
    # Should match the longer GT because candidate is a substring of it
    # and overlap is higher with the more specific GT
    matched_gt = r.matched[0]["ground_truth"]["event_title"]
    assert "France" in matched_gt


# ═══════════════════════════════════════════════════════════════
# Metrics tests
# ═══════════════════════════════════════════════════════════════

def test_perfect_metrics():
    m = compute_metrics(total_gt=5, total_cand=5, tp=5, fp=0, fn=0)
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert m.f1_score == 1.0

def test_zero_tp():
    m = compute_metrics(total_gt=5, total_cand=3, tp=0, fp=3, fn=5)
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.f1_score == 0.0

def test_partial_metrics():
    m = compute_metrics(total_gt=10, total_cand=8, tp=6, fp=2, fn=4)
    assert abs(m.precision - 0.75) < 1e-6
    assert abs(m.recall - 0.6) < 1e-6


# ═══════════════════════════════════════════════════════════════
# Taxonomy tests
# ═══════════════════════════════════════════════════════════════

def test_fp_editorial():
    art = _art("Editorial: Why the budget matters")
    assert classify_false_positive(art, set()) == "editorial_opinion"

def test_fp_irrelevant():
    art = _art("Something totally random")
    assert classify_false_positive(art, set()) == "irrelevant"

def test_fn_major_news():
    art = _art("Supreme Court strikes down controversial law on sedition")
    assert classify_false_negative(art) == "missed_major_news"

def test_fn_secondary_news():
    art = _art("Local fair opens")
    assert classify_false_negative(art) == "missed_secondary_news"


# ═══════════════════════════════════════════════════════════════
# Run
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import unittest
    # Discover and run all test_* functions
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Get all test functions from this module
    current_module = sys.modules[__name__]
    for name in dir(current_module):
        if name.startswith("test_"):
            func = getattr(current_module, name)
            # Wrap bare functions into unittest.TestCase
            class _TC(unittest.TestCase):
                pass
            setattr(_TC, name, lambda self, f=func: f())
            suite.addTest(_TC(name))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
