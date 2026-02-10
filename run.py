#!/usr/bin/env python3
"""
run.py — Entry point for the News Article Benchmarking Pipeline.

Usage:
    python run.py
    python run.py --gt path/to/gt.json --cand path/to/cand.json --out path/to/output/
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path so `core` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.loader import load_json
from core.matcher import match_articles
from core.metrics import compute_metrics
from core.taxonomy import annotate_errors
from core.reporter import write_artifacts, print_report


# ────────────────────────────────────────────────────────────
# Defaults
# ────────────────────────────────────────────────────────────
DEFAULT_GT_PATH = Path(__file__).parent / "data" / "input" / "ground_truth.json"
DEFAULT_CAND_PATH = Path(__file__).parent / "data" / "input" / "candidate.json"
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "data" / "output"


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark candidate news extraction against ground truth.",
    )
    parser.add_argument(
        "--gt", type=str, default=str(DEFAULT_GT_PATH),
        help="Path to ground truth JSON file.",
    )
    parser.add_argument(
        "--cand", type=str, default=str(DEFAULT_CAND_PATH),
        help="Path to candidate JSON file.",
    )
    parser.add_argument(
        "--out", type=str, default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory for artifacts.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger("benchmark")

    # ── 1. Load data ──────────────────────────────────────────
    logger.info("Loading ground truth from: %s", args.gt)
    ground_truth = load_json(args.gt)

    logger.info("Loading candidates from: %s", args.cand)
    candidates = load_json(args.cand)

    if not ground_truth:
        logger.error("Ground truth is empty. Cannot benchmark.")
        sys.exit(1)

    if not candidates:
        logger.warning("Candidate list is empty. All GT articles will be FN.")

    # ── 2. Match ──────────────────────────────────────────────
    logger.info("Running substring matcher...")
    match_result = match_articles(ground_truth, candidates)

    tp = len(match_result.matched)
    fp = len(match_result.false_positives)
    fn = len(match_result.false_negatives)
    logger.info("Matching complete: TP=%d, FP=%d, FN=%d", tp, fp, fn)

    # ── 3. Compute metrics ────────────────────────────────────
    metrics = compute_metrics(
        total_gt=len(ground_truth),
        total_cand=len(candidates),
        tp=tp,
        fp=fp,
        fn=fn,
    )

    # ── 4. Annotate errors ────────────────────────────────────
    annotated_fp, annotated_fn = annotate_errors(
        false_positives=match_result.false_positives,
        false_negatives=match_result.false_negatives,
        matched_pairs=match_result.matched,
    )

    # ── 5. Write artifacts ────────────────────────────────────
    artifact_paths = write_artifacts(
        output_dir=args.out,
        matched=match_result.matched,
        false_positives=annotated_fp,
        false_negatives=annotated_fn,
        metrics=metrics,
    )

    # ── 6. Print report ──────────────────────────────────────
    print_report(
        metrics=metrics,
        matched=match_result.matched,
        false_positives=annotated_fp,
        false_negatives=annotated_fn,
        artifact_paths=artifact_paths,
    )

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
