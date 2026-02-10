"""
matcher.py — Deterministic substring-based one-to-one article matcher.

Algorithm:
  1. Normalize all titles.
  2. For every (candidate, gt) pair, check bidirectional substring containment.
  3. Score matches by overlap ratio (tighter = better).
  4. Greedy assignment: sort by score descending, assign each candidate to at most
     one GT article and vice versa.

Edge cases handled:
  - Empty normalized titles → skip (never match)
  - Multiple substring matches → pick tightest overlap
  - Duplicate titles → first-come-first-served via greedy pass
"""

from dataclasses import dataclass, field
from typing import Any

from core.normalizer import normalize_title


@dataclass
class MatchResult:
    """Complete output of the matching pass."""
    matched: list[dict[str, Any]] = field(default_factory=list)        # TP pairs
    false_positives: list[dict[str, Any]] = field(default_factory=list) # unmatched candidates
    false_negatives: list[dict[str, Any]] = field(default_factory=list) # unmatched GT articles


@dataclass
class _CandidatePair:
    """Internal: a potential match between a candidate and a GT article."""
    cand_idx: int
    gt_idx: int
    overlap_score: float  # lower = tighter match (1.0 = exact)
    norm_cand: str
    norm_gt: str


def _compute_overlap(norm_a: str, norm_b: str) -> float:
    """
    Overlap score: ratio of shorter to longer string length.
    Returns a value in (0, 1] where 1.0 means identical length (best).
    We invert for sorting: higher is better.
    """
    len_a, len_b = len(norm_a), len(norm_b)
    if len_a == 0 or len_b == 0:
        return 0.0
    return min(len_a, len_b) / max(len_a, len_b)


def match_articles(
    ground_truth: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> MatchResult:
    """
    Match candidate articles against ground truth using substring containment.

    Returns MatchResult with TP (matched), FP (false_positives), FN (false_negatives).
    """
    result = MatchResult()

    # --- Pre-normalize all titles ---
    gt_norms: list[str] = []
    for art in ground_truth:
        gt_norms.append(normalize_title(art.get("event_title")))

    cand_norms: list[str] = []
    for art in candidates:
        cand_norms.append(normalize_title(art.get("event_title")))

    # --- Build candidate pairs (all valid substring matches) ---
    pairs: list[_CandidatePair] = []

    for ci, cn in enumerate(cand_norms):
        if not cn:
            # Empty candidate title — can never match. Will be FP.
            continue
        for gi, gn in enumerate(gt_norms):
            if not gn:
                continue
            # Bidirectional substring check
            if cn in gn or gn in cn:
                score = _compute_overlap(cn, gn)
                pairs.append(_CandidatePair(
                    cand_idx=ci,
                    gt_idx=gi,
                    overlap_score=score,
                    norm_cand=cn,
                    norm_gt=gn,
                ))

    # --- Greedy one-to-one assignment (best overlap first) ---
    pairs.sort(key=lambda p: p.overlap_score, reverse=True)  # highest overlap first

    assigned_cands: set[int] = set()
    assigned_gts: set[int] = set()

    for pair in pairs:
        if pair.cand_idx in assigned_cands or pair.gt_idx in assigned_gts:
            continue
        # Assign this match
        assigned_cands.add(pair.cand_idx)
        assigned_gts.add(pair.gt_idx)

        result.matched.append({
            "candidate": candidates[pair.cand_idx],
            "ground_truth": ground_truth[pair.gt_idx],
            "match_meta": {
                "normalized_candidate_title": pair.norm_cand,
                "normalized_gt_title": pair.norm_gt,
                "overlap_score": round(pair.overlap_score, 4),
                "match_type": "exact" if pair.norm_cand == pair.norm_gt else "substring",
            },
        })

    # --- Collect FP (unmatched candidates) ---
    for ci, cand in enumerate(candidates):
        if ci not in assigned_cands:
            result.false_positives.append(cand)

    # --- Collect FN (unmatched GT) ---
    for gi, gt in enumerate(ground_truth):
        if gi not in assigned_gts:
            result.false_negatives.append(gt)

    return result
