"""Shared helpers for the RAGAS converter."""

import math
from typing import Optional


def parse_score(value: object) -> Optional[float]:
    """Parse one CSV cell as a score, returning None when it carries none.

    RAGAS writes a failed or uncomputed metric as an empty cell (pandas'
    default NaN rendering) or as the literal ``nan``; both mean the sample
    has no score for that metric, which is also how RAGAS itself aggregates
    (its headline numbers are NaN-skipping means). Any other cell that
    does not parse as a finite number is not a score either; the adapter
    distinguishes those from empty cells and rejects them by name.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return number if math.isfinite(number) else None
    text = str(value).strip()
    if not text or text.lower() in {'nan', 'none'}:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None
