"""Whisper-compatible transcription → timed Segments."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

from . import audio as audio_mod
from .config import Config
from .llm import LLM
from .models import Segment


def transcribe_audio(
    video: str | Path,
    config: Config,
    llm: LLM,
    stream_index: Optional[int] = None,
    language: Optional[str] = None,
) -> tuple[list[Segment], Optional[str]]:
    """Transcribe an audio track to segments. Returns (segments, detected_lang).

    Long audio is chunked and timestamps are offset back onto the global
    timeline.
    """
    chunk_seconds = config.get("audio", "chunk_seconds", default=600)
    with tempfile.TemporaryDirectory() as td:
        wav = audio_mod.extract_wav(video, Path(td) / "audio.wav", stream_index)
        chunks = audio_mod.chunk_wav(wav, Path(td) / "chunks", chunk_seconds)
        if not chunks:
            chunks = [wav]

        segments: list[Segment] = []
        detected: Optional[str] = language
        for ci, chunk in enumerate(chunks):
            offset = ci * chunk_seconds
            result = llm.transcribe(chunk, language=language)
            if detected is None:
                detected = getattr(result, "language", None)
            for seg in _iter_segments(result):
                start = float(seg.get("start", 0.0)) + offset
                end = float(seg.get("end", start)) + offset
                text = (seg.get("text") or "").strip()
                if text:
                    segments.append(
                        Segment(
                            start=start,
                            end=end,
                            text=text,
                            source="audio",
                            confidence=0.9,
                            lang=detected,
                        )
                    )
    _reindex(segments)
    return segments, detected


def _iter_segments(result) -> list[dict]:
    """Normalize verbose_json (object or dict) into a list of segment dicts."""
    segs = getattr(result, "segments", None)
    if segs is None and isinstance(result, dict):
        segs = result.get("segments")
    if not segs:
        # No segment timing: fall back to one whole-text segment.
        text = getattr(result, "text", None) or (
            result.get("text") if isinstance(result, dict) else ""
        )
        return [{"start": 0.0, "end": 0.0, "text": text}] if text else []
    out = []
    for s in segs:
        if isinstance(s, dict):
            out.append(s)
        else:
            out.append(
                {
                    "start": getattr(s, "start", 0.0),
                    "end": getattr(s, "end", 0.0),
                    "text": getattr(s, "text", ""),
                }
            )
    return out


def _reindex(segments: list[Segment]) -> None:
    for i, s in enumerate(segments, 1):
        s.index = i
