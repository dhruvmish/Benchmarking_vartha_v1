"""
metrics.py — Precision / Recall / F1 computation.

All metrics are deterministic and require zero external dependencies.
"""

from dataclasses import dataclass


@dataclass
class BenchmarkMetrics:
    """Container for all benchmarking metrics."""
    total_ground_truth: int
    total_candidates: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float

    def to_dict(self) -> dict:
        return {
            "total_ground_truth": self.total_ground_truth,
            "total_candidates": self.total_candidates,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1_score": round(self.f1_score, 4),
        }


def compute_metrics(
    total_gt: int,
    total_cand: int,
    tp: int,
    fp: int,
    fn: int,
) -> BenchmarkMetrics:
    """
    Compute precision, recall, and F1 with safe division.

    Precision = TP / (TP + FP)   — of what we found, how much was correct?
    Recall    = TP / (TP + FN)   — of what exists, how much did we find?
    F1        = 2·P·R / (P + R)  — harmonic mean
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return BenchmarkMetrics(
        total_ground_truth=total_gt,
        total_candidates=total_cand,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1_score=f1,
    )
