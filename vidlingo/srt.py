"""SRT (de)serialization helpers built on the `srt` library."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import srt as srtlib

from .models import Segment


def segments_to_srt(segments: list[Segment], use_translated: bool = False) -> str:
    subs = []
    for i, seg in enumerate(segments, 1):
        text = seg.text
        subs.append(
            srtlib.Subtitle(
                index=i,
                start=timedelta(seconds=max(0.0, seg.start)),
                end=timedelta(seconds=max(seg.start + 0.5, seg.end)),
                content=text,
            )
        )
    return srtlib.compose(subs)


def write_srt(segments: list[Segment], path: str | Path) -> Path:
    path = Path(path)
    path.write_text(segments_to_srt(segments), encoding="utf-8")
    return path


def write_text_lines_srt(items: list[tuple[float, float, str]], path: str | Path) -> Path:
    """Write (start, end, text) tuples directly to an SRT file."""
    segs = [Segment(start=s, end=e, text=t) for s, e, t in items]
    return write_srt(segs, path)


def read_srt(path: str | Path) -> list[Segment]:
    text = Path(path).read_text(errors="ignore", encoding="utf-8")
    return parse_srt(text)


def parse_srt(text: str) -> list[Segment]:
    segs = []
    for sub in srtlib.parse(text):
        segs.append(
            Segment(
                start=sub.start.total_seconds(),
                end=sub.end.total_seconds(),
                text=sub.content.strip(),
                source="srt",
                index=sub.index or 0,
            )
        )
    return segs
