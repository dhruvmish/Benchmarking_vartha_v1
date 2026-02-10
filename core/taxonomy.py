"""
taxonomy.py — Deterministic error classification for FP and FN.

No LLM calls. Uses keyword heuristics only.

False Positive categories:
  - editorial_opinion:   title contains opinion/editorial/column keywords
  - duplicate_framing:   title is a near-duplicate of a matched TP title
  - irrelevant:          default / catch-all

False Negative categories:
  - missed_major_news:   high-importance signals (keywords + title length)
  - missed_secondary_news: everything else
"""

from typing import Any

from core.normalizer import normalize_title


# ---------- keyword sets (all lowercase, post-normalization) ----------

_OPINION_KEYWORDS: set[str] = {
    "editorial", "opinion", "column", "op ed", "oped",
    "perspective", "commentary", "analysis", "view",
    "letter to the editor", "letters to editor",
}

_MAJOR_NEWS_KEYWORDS: set[str] = {
    "supreme court", "parliament", "prime minister", "president",
    "election", "budget", "gdp", "rbi", "reserve bank",
    "earthquake", "cyclone", "flood", "terror", "attack",
    "war", "ceasefire", "nuclear", "missile",
    "modi", "rahul gandhi", "amit shah",
    "un general assembly", "g20", "brics", "nato",
    "isro", "chandrayaan", "gaganyaan",
}


def classify_false_positive(
    article: dict[str, Any],
    matched_titles: set[str],
) -> str:
    """
    Classify a false-positive article into an error category.

    Args:
        article:        The unmatched candidate article dict.
        matched_titles: Set of normalized titles from TP matches, used to detect
                        duplicate framings.
    """
    norm = normalize_title(article.get("event_title"))

    # Check editorial / opinion
    for kw in _OPINION_KEYWORDS:
        if kw in norm:
            return "editorial_opinion"

    # Check duplicate framing: if this FP's title is very close to any TP title
    # (shares >60% of words), it's likely a re-framing of the same event.
    if norm and matched_titles:
        fp_words = set(norm.split())
        for tp_title in matched_titles:
            tp_words = set(tp_title.split())
            if not tp_words:
                continue
            overlap = len(fp_words & tp_words) / max(len(fp_words), 1)
            if overlap >= 0.6:
                return "duplicate_framing"

    return "irrelevant"


def classify_false_negative(article: dict[str, Any]) -> str:
    """
    Classify a false-negative (missed GT article) into an error category.
    """
    norm = normalize_title(article.get("event_title"))

    # Major news: keyword hit OR long title (proxy for detailed/important headline)
    for kw in _MAJOR_NEWS_KEYWORDS:
        if kw in norm:
            return "missed_major_news"

    # Heuristic: titles with 8+ words tend to be substantive headlines
    if len(norm.split()) >= 8:
        return "missed_major_news"

    return "missed_secondary_news"


def annotate_errors(
    false_positives: list[dict[str, Any]],
    false_negatives: list[dict[str, Any]],
    matched_pairs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Annotate FP and FN lists with error_category fields.
    Returns copies with annotations — does not mutate originals.
    """
    # Build set of matched (TP) normalized titles for duplicate-framing detection
    matched_titles: set[str] = set()
    for pair in matched_pairs:
        cand = pair.get("candidate", {})
        matched_titles.add(normalize_title(cand.get("event_title")))

    annotated_fp = []
    for art in false_positives:
        entry = {**art, "error_category": classify_false_positive(art, matched_titles)}
        annotated_fp.append(entry)

    annotated_fn = []
    for art in false_negatives:
        entry = {**art, "error_category": classify_false_negative(art)}
        annotated_fn.append(entry)

    return annotated_fp, annotated_fn
