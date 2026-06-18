"""Stage 2: turn a selected SourceInfo into timed Segments.

Direct subtitle sources (sidecar files, muxed streams) use no AI; audio and
hardcoded sources invoke transcription / OCR.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from . import frames as frames_mod
from . import ocr as ocr_mod
from . import srt as srt_mod
from . import transcribe as transcribe_mod
from .config import Config
from .llm import LLM
from .models import Segment, SourceInfo


def extract_source(
    video: str | Path,
    source: SourceInfo,
    config: Config,
    llm: Optional[LLM] = None,
) -> list[Segment]:
    if source.kind == "srt":
        return _from_sidecar(source.ref)
    if source.kind == "sub":
        return _from_muxed_sub(video, int(source.ref))
    if source.kind == "audio":
        if llm is None:
            raise RuntimeError("Audio transcription requires an AI client.")
        idx = int(source.ref) if str(source.ref).isdigit() else None
        segs, _ = transcribe_mod.transcribe_audio(
            video, config, llm, stream_index=idx, language=None
        )
        return segs
    if source.kind == "hardcoded":
        return _from_hardcoded(video, config, llm)
    raise RuntimeError(f"Unsupported source kind: {source.kind}")


def _from_sidecar(path: str) -> list[Segment]:
    segs = srt_mod.read_srt(path)
    for s in segs:
        s.source = "srt"
    return segs


def _from_muxed_sub(video: str | Path, stream_index: int) -> list[Segment]:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "sub.srt"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(video), "-map", f"0:{stream_index}", str(out)],
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed extracting subtitle stream: {e.stderr.strip()}") from e
        segs = srt_mod.read_srt(out)
    for s in segs:
        s.source = "sub"
    return segs


def _from_hardcoded(
    video: str | Path, config: Config, llm: Optional[LLM]
) -> list[Segment]:
    scene = config.get("ocr", "scene_threshold", default=0.4)
    with tempfile.TemporaryDirectory() as td:
        fr = frames_mod.sample_scene(video, td, scene_threshold=scene)
        segs = ocr_mod.ocr_frames(fr, config, llm)
    return segs
