"""
loader.py — Safe JSON ingestion with validation.

Handles:
- Malformed JSON (returns empty list + logs error)
- Non-list top-level structures
- Missing required fields (event_title, topic, country, summary)
- Records with empty/null titles (flagged but included)
- Duplicate title detection (warns but keeps all)
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Fields that MUST exist on every record (may be empty/null, but key must be present)
REQUIRED_FIELDS = {"event_title", "topic", "country", "summary"}

# Fields that are OPTIONAL and must NOT be evaluated
OPTIONAL_FIELDS = {"explanation", "pyq", "sample_questions"}


def load_json(filepath: str | Path) -> list[dict[str, Any]]:
    """
    Load and validate a JSON file of news articles.

    Returns a list of dicts. Each dict is guaranteed to have all REQUIRED_FIELDS
    (with defaults applied for missing ones). Optional fields are stripped.
    """
    filepath = Path(filepath)

    if not filepath.exists():
        logger.error("File not found: %s", filepath)
        sys.exit(1)

    if not filepath.suffix.lower() == ".json":
        logger.warning("File does not have .json extension: %s", filepath)

    # --- Parse JSON safely ---
    try:
        raw = filepath.read_text(encoding="utf-8")
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.error("Malformed JSON in %s: %s", filepath, exc)
        return []
    except Exception as exc:
        logger.error("Could not read %s: %s", filepath, exc)
        return []

    # --- Ensure top-level is a list ---
    if isinstance(data, dict):
        # Common pattern: {"articles": [...]}  — try to unwrap
        for key in ("articles", "data", "items", "results", "events"):
            if key in data and isinstance(data[key], list):
                logger.info("Unwrapped top-level key '%s' from %s", key, filepath)
                data = data[key]
                break
        else:
            logger.error("Top-level JSON in %s is a dict without a known list key.", filepath)
            return []

    if not isinstance(data, list):
        logger.error("Expected a JSON list in %s, got %s", filepath, type(data).__name__)
        return []

    # --- Validate and clean each record ---
    cleaned: list[dict[str, Any]] = []
    seen_titles: dict[str, int] = {}

    for idx, record in enumerate(data):
        if not isinstance(record, dict):
            logger.warning("Skipping non-dict record at index %d in %s", idx, filepath)
            continue

        # Apply defaults for missing required fields
        for field in REQUIRED_FIELDS:
            if field not in record:
                logger.warning(
                    "Record %d in %s missing field '%s' — defaulting to empty string.",
                    idx, filepath, field,
                )
                record[field] = ""

        # Strip optional fields (they must NOT influence evaluation)
        for opt in OPTIONAL_FIELDS:
            record.pop(opt, None)

        # Track duplicate titles
        title = str(record.get("event_title", "") or "").strip()
        if title:
            seen_titles[title] = seen_titles.get(title, 0) + 1
            if seen_titles[title] > 1:
                logger.warning(
                    "Duplicate title '%s' (occurrence #%d) in %s",
                    title, seen_titles[title], filepath,
                )

        cleaned.append(record)

    logger.info("Loaded %d records from %s", len(cleaned), filepath)
    return cleaned
