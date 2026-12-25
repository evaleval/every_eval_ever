"""Shared helpers for the RAGAS converter."""

import math
import re
from typing import Optional

# A plain ASCII decimal: optional sign, digits with an optional
# fractional part (or a fraction with a leading dot), and an
# optional exponent. Deliberately narrower than float(): no
# underscore groupings, no digits outside ASCII, no 'inf' spellings.
_SCORE_PATTERN = re.compile(
    r'[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?'
)


def parse_score(value: object) -> Optional[float]:
    """Parse one CSV cell as a score, returning None when it carries none.

    RAGAS writes a failed or uncomputed metric as an empty cell (pandas'
    default NaN rendering) or as the literal ``nan``; both mean the sample
    has no score for that metric, which is also how RAGAS itself aggregates
    (its headline numbers are means that skip NaN values). A score cell is a plain
    ASCII decimal representation of a finite number. Any other cell is
    not a score either; the adapter distinguishes those from empty cells
    and rejects them by name.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return number if math.isfinite(number) else None
    text = str(value).strip()
    if not text or text.lower() == 'nan':
        return None
    if not _SCORE_PATTERN.fullmatch(text):
        return None
    number = float(text)
    return number if math.isfinite(number) else None
