# News Article Benchmarking Pipeline

## Overview
Production-grade benchmarking pipeline that evaluates a **candidate** news extraction pipeline
against a **ground truth** pipeline. Both pipelines extract from **The Hindu** newspaper.

## Directory Structure
```
benchmark_pipeline/
├── run.py                  # Entry point
├── README.md
├── core/
│   ├── __init__.py
│   ├── normalizer.py       # Title normalization (unicode, punctuation, whitespace)
│   ├── matcher.py          # Substring-based one-to-one matching engine
│   ├── metrics.py          # Precision / Recall / F1 computation
│   ├── taxonomy.py         # Error classification for FP and FN
│   ├── reporter.py         # Console report + JSON artifact generation
│   └── loader.py           # Safe JSON ingestion with validation
├── data/
│   ├── input/              # Place ground_truth.json and candidate.json here
│   └── output/             # Pipeline writes matched.json, false_*.json, metrics.json
└── tests/
    └── test_pipeline.py    # Unit tests
```

## Matching Logic

### Why Substring Matching Is Valid
Both pipelines extract from **the same newspaper** (The Hindu). Therefore:
- Article titles are **identical or near-identical** across pipelines.
- The candidate pipeline may truncate or slightly rephrase titles.
- A ground truth title like `"India launches new satellite program for rural connectivity"`
  and a candidate title like `"India launches new satellite program"` share a clear substring.

### Algorithm
1. **Normalize** both titles: lowercase → strip unicode quotes/dashes → remove punctuation
   → collapse whitespace → strip.
2. **Match** if `norm_candidate ⊂ norm_gt` OR `norm_gt ⊂ norm_candidate`.
3. **Score** each match by `len(longer) / max(len(shorter), 1)` — tighter overlap = better.
4. **Greedy one-to-one assignment**: sort candidate–GT pairs by overlap descending,
   assign greedily so each candidate and each GT article is used at most once.
5. **Skip** empty normalized titles entirely.

### Metrics
| Metric    | Formula                          |
|-----------|----------------------------------|
| TP        | # matched pairs                  |
| FP        | # candidate articles unmatched   |
| FN        | # ground truth articles unmatched|
| Precision | TP / (TP + FP)                   |
| Recall    | TP / (TP + FN)                   |
| F1        | 2·P·R / (P + R)                 |

### Error Taxonomy
**False Positives** (candidate found something not in GT):
- `editorial_opinion` — opinion/editorial pieces that GT correctly excluded
- `duplicate_framing` — same event as a TP but different angle/title
- `irrelevant` — genuinely off-topic or noise

**False Negatives** (GT has it, candidate missed it):
- `missed_major_news` — high-importance event (heuristic: title length + keyword signals)
- `missed_secondary_news` — lower-priority article

## Usage
```bash
# Place your JSON files:
#   data/input/ground_truth.json
#   data/input/candidate.json

python run.py

# Or specify paths:
python run.py --gt path/to/gt.json --cand path/to/cand.json --out path/to/output/
```

## Extending with Fuzzy Matching
To add fuzzy matching later:
1. Install `rapidfuzz`: `pip install rapidfuzz`
2. In `core/matcher.py`, add a `FuzzyMatcher` class that computes token-sort ratio.
3. Use a configurable threshold (e.g., 85).
4. Chain matchers: try substring first, then fuzzy for unmatched residuals.
The architecture is designed to make this a drop-in extension.
