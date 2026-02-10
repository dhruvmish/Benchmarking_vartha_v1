"""
reporter.py — Console report + JSON artifact generation.

Produces:
  - matched.json          (TP pairs with match metadata)
  - false_positives.json  (unmatched candidates with error_category)
  - false_negatives.json  (unmatched GT articles with error_category)
  - metrics.json          (precision, recall, F1, counts)

Also prints a clean summary to stdout.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.metrics import BenchmarkMetrics

logger = logging.getLogger(__name__)

_SEPARATOR = "=" * 72


def _write_json(data: Any, path: Path) -> None:
    """Write JSON with consistent formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    logger.info("Wrote %s", path)


def write_artifacts(
    output_dir: str | Path,
    matched: list[dict[str, Any]],
    false_positives: list[dict[str, Any]],
    false_negatives: list[dict[str, Any]],
    metrics: BenchmarkMetrics,
) -> dict[str, Path]:
    """
    Write all JSON artifacts to output_dir.
    Returns dict of artifact name → file path.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    # matched.json
    p = out / "matched.json"
    _write_json(matched, p)
    paths["matched"] = p

    # false_positives.json
    p = out / "false_positives.json"
    _write_json(false_positives, p)
    paths["false_positives"] = p

    # false_negatives.json
    p = out / "false_negatives.json"
    _write_json(false_negatives, p)
    paths["false_negatives"] = p

    # metrics.json (enriched with timestamp)
    p = out / "metrics.json"
    metrics_dict = metrics.to_dict()
    metrics_dict["generated_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(metrics_dict, p)
    paths["metrics"] = p

    return paths


def print_report(
    metrics: BenchmarkMetrics,
    matched: list[dict[str, Any]],
    false_positives: list[dict[str, Any]],
    false_negatives: list[dict[str, Any]],
    artifact_paths: dict[str, Path],
) -> None:
    """Print a clean benchmarking report to stdout."""

    print()
    print(_SEPARATOR)
    print("  NEWS ARTICLE BENCHMARKING REPORT")
    print(f"  Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(_SEPARATOR)

    # --- Counts ---
    print()
    print(f"  Ground Truth articles : {metrics.total_ground_truth}")
    print(f"  Candidate articles    : {metrics.total_candidates}")
    print()
    print(f"  True Positives  (TP)  : {metrics.true_positives}")
    print(f"  False Positives (FP)  : {metrics.false_positives}")
    print(f"  False Negatives (FN)  : {metrics.false_negatives}")

    # --- Metrics ---
    print()
    print(f"  Precision : {metrics.precision:.4f}")
    print(f"  Recall    : {metrics.recall:.4f}")
    print(f"  F1 Score  : {metrics.f1_score:.4f}")

    # --- Match quality ---
    if matched:
        exact = sum(
            1 for m in matched
            if m.get("match_meta", {}).get("match_type") == "exact"
        )
        substr = len(matched) - exact
        print()
        print(f"  Match breakdown: {exact} exact, {substr} substring")

    # --- FP taxonomy ---
    if false_positives:
        fp_cats: dict[str, int] = {}
        for fp in false_positives:
            cat = fp.get("error_category", "unknown")
            fp_cats[cat] = fp_cats.get(cat, 0) + 1
        print()
        print("  False Positive categories:")
        for cat, count in sorted(fp_cats.items()):
            print(f"    {cat:25s} : {count}")

    # --- FN taxonomy ---
    if false_negatives:
        fn_cats: dict[str, int] = {}
        for fn_ in false_negatives:
            cat = fn_.get("error_category", "unknown")
            fn_cats[cat] = fn_cats.get(cat, 0) + 1
        print()
        print("  False Negative categories:")
        for cat, count in sorted(fn_cats.items()):
            print(f"    {cat:25s} : {count}")

    # --- Artifacts ---
    print()
    print("  Artifacts written:")
    for name, path in artifact_paths.items():
        print(f"    {name:20s} → {path}")

    print()
    print(_SEPARATOR)
    print()
