"""Stage 3: combine two source timelines into one, deduping overlaps."""

from __future__ import annotations

from difflib import SequenceMatcher

from .models import Segment

TIME_TOLERANCE = 1.0  # seconds of overlap/proximity to consider lines "co-timed"
SIM_THRESHOLD = 0.8  # text similarity above which co-timed lines are duplicates


def merge_segments(*lists: list[Segment]) -> list[Segment]:
    """Merge segment lists, sort by start time, and drop near-duplicates.

    When two co-timed segments have similar text, the higher-confidence one is
    kept. A single list passes through unchanged (just re-sorted/indexed).
    """
    combined: list[Segment] = []
    for lst in lists:
        combined.extend(lst)
    combined.sort(key=lambda s: (s.start, s.end))

    result: list[Segment] = []
    for seg in combined:
        dup_idx = _find_duplicate(result, seg)
        if dup_idx is None:
            result.append(seg)
        else:
            # Keep whichever we trust more; widen the time span to cover both.
            existing = result[dup_idx]
            keep, drop = (
                (existing, seg) if existing.confidence >= seg.confidence else (seg, existing)
            )
            keep.start = min(existing.start, seg.start)
            keep.end = max(existing.end, seg.end)
            result[dup_idx] = keep

    result.sort(key=lambda s: (s.start, s.end))
    for i, s in enumerate(result, 1):
        s.index = i
    return result


def _find_duplicate(existing: list[Segment], seg: Segment) -> int | None:
    for i, other in enumerate(existing):
        proximate = (
            seg.overlaps(other) > 0
            or abs(seg.start - other.start) <= TIME_TOLERANCE
        )
        if proximate and _similar(seg.text, other.text) >= SIM_THRESHOLD:
            return i
    return None


def _similar(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def _norm(s: str) -> str:
    return " ".join(s.lower().split())
