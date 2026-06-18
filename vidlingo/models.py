"""Core data structures shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

SourceKind = Literal["srt", "sub", "audio", "hardcoded"]


@dataclass
class Segment:
    """A single timed line of text on a timeline."""

    start: float  # seconds
    end: float  # seconds
    text: str
    source: SourceKind = "srt"
    confidence: float = 1.0  # 0..1
    lang: Optional[str] = None
    index: int = 0

    def overlaps(self, other: "Segment") -> float:
        """Return the overlap duration in seconds with another segment."""
        return max(0.0, min(self.end, other.end) - max(self.start, other.start))


@dataclass
class TranslatedSegment:
    """A segment plus its translation and QA metadata."""

    segment: Segment
    target_lang: str
    translated: str = ""
    qa_score: Optional[int] = None  # 1..5
    qa_notes: str = ""

    @property
    def start(self) -> float:
        return self.segment.start

    @property
    def end(self) -> float:
        return self.segment.end


@dataclass
class SubStream:
    """A subtitle or audio stream inside the container."""

    index: int  # ffmpeg stream index
    kind: Literal["audio", "subtitle"]
    codec: str = ""
    language: Optional[str] = None
    title: Optional[str] = None


@dataclass
class SourceInfo:
    """One selectable input source detected in Stage 0."""

    kind: SourceKind
    ref: str  # track index (as str) or sidecar file path
    language: Optional[str] = None
    confidence: float = 1.0
    needs_ai: bool = False
    detail: str = ""

    def label(self) -> str:
        bits = [self.kind]
        if self.ref:
            bits.append(f"#{self.ref}" if self.kind in ("sub", "audio") else self.ref)
        if self.language:
            bits.append(f"lang={self.language}")
        if self.needs_ai:
            bits.append("[AI]")
        if self.detail:
            bits.append(f"({self.detail})")
        return " ".join(bits)


@dataclass
class AnalysisReport:
    """Result of Stage 0 analysis."""

    path: str
    container: str = ""
    duration: float = 0.0
    sources: list[SourceInfo] = field(default_factory=list)

    def find(self, kind: SourceKind, ref: Optional[str] = None) -> Optional[SourceInfo]:
        for s in self.sources:
            if s.kind == kind and (ref is None or str(s.ref) == str(ref)):
                return s
        return None
