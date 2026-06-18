"""Stage 0: detect available input sources and their languages."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from . import audio as audio_mod
from . import frames as frames_mod
from . import ocr as ocr_mod
from .config import Config
from .langutil import detect_lang
from .llm import LLM
from .models import AnalysisReport, SourceInfo
from .probe import Probe

SIDECAR_EXTS = (".srt", ".ass", ".vtt")


def analyze(
    video: str | Path,
    config: Config,
    llm: Optional[LLM] = None,
    detect_audio_lang: bool = True,
) -> AnalysisReport:
    """Build an AnalysisReport listing every selectable input source."""
    video = Path(video)
    probe = Probe(video)
    report = AnalysisReport(
        path=str(video), container=probe.container, duration=probe.duration
    )

    report.sources.extend(_detect_sidecar(video))
    report.sources.extend(_detect_muxed_subs(video, probe))
    report.sources.extend(_detect_audio(video, probe, config, llm, detect_audio_lang))
    hard = _detect_hardcoded(video, probe, config)
    if hard:
        report.sources.append(hard)

    return report


# -- sidecar subtitle files ---------------------------------------------
def _detect_sidecar(video: Path) -> list[SourceInfo]:
    out = []
    stem = video.stem
    for f in sorted(video.parent.glob(f"{stem}*")):
        if f.suffix.lower() in SIDECAR_EXTS and f != video:
            lang = None
            try:
                text = f.read_text(errors="ignore")[:4000]
                lang = detect_lang(_strip_srt(text))
            except Exception:
                pass
            out.append(
                SourceInfo(
                    kind="srt",
                    ref=str(f),
                    language=lang,
                    confidence=1.0,
                    needs_ai=False,
                    detail=f.name,
                )
            )
    return out


def _strip_srt(text: str) -> str:
    lines = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.isdigit() or "-->" in ln:
            continue
        lines.append(ln)
    return " ".join(lines)


# -- muxed subtitle streams ---------------------------------------------
def _detect_muxed_subs(video: Path, probe: Probe) -> list[SourceInfo]:
    out = []
    for s in probe.subtitle_streams():
        lang = s.language
        if not lang or lang in ("und", "unknown"):
            lang = _sample_sub_lang(video, s.index)
        out.append(
            SourceInfo(
                kind="sub",
                ref=str(s.index),
                language=lang,
                confidence=1.0,
                needs_ai=False,
                detail=f"{s.codec}{' · ' + s.title if s.title else ''}",
            )
        )
    return out


def _sample_sub_lang(video: Path, index: int) -> Optional[str]:
    """Extract a small slice of a subtitle stream to detect its language."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as tmp:
            out = tmp.name
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video), "-map", f"0:{index}", "-t", "120", out],
            capture_output=True,
            text=True,
            check=True,
        )
        text = _strip_srt(Path(out).read_text(errors="ignore"))
        return detect_lang(text)
    except Exception:
        return None


# -- audio streams -------------------------------------------------------
def _detect_audio(
    video: Path,
    probe: Probe,
    config: Config,
    llm: Optional[LLM],
    detect_audio_lang: bool,
) -> list[SourceInfo]:
    out = []
    for s in probe.audio_streams():
        lang = s.language if s.language not in (None, "und", "unknown") else None
        if lang is None and detect_audio_lang and llm is not None:
            lang = _sample_audio_lang(video, s.index, config, llm)
        out.append(
            SourceInfo(
                kind="audio",
                ref=str(s.index),
                language=lang,
                confidence=0.9,
                needs_ai=True,
                detail=f"{s.codec} (transcription)",
            )
        )
    return out


def _sample_audio_lang(
    video: Path, index: int, config: Config, llm: LLM
) -> Optional[str]:
    seconds = config.get("audio", "sample_seconds", default=30)
    try:
        with tempfile.TemporaryDirectory() as td:
            clip = audio_mod.sample_clip(
                video, Path(td) / "sample.wav", start=0.0, duration=seconds, stream_index=index
            )
            result = llm.transcribe(clip)
            return getattr(result, "language", None)
    except Exception:
        return None


# -- hardcoded (burned-in) subtitles ------------------------------------
def _detect_hardcoded(video: Path, probe: Probe, config: Config) -> Optional[SourceInfo]:
    if not probe.has_video():
        return None
    langs = config.get("ocr", "tesseract_langs", default=["eng"])
    band = config.get("ocr", "subtitle_band", default=0.25)
    try:
        with tempfile.TemporaryDirectory() as td:
            fr = frames_mod.sample_uniform(video, td, count=8, duration=probe.duration)
            texts = ocr_mod.quick_ocr_sample(fr, langs, band)
    except Exception:
        return None

    hits = [t for t in texts if len(t.strip()) >= 3]
    if not texts:
        return None
    coverage = len(hits) / len(texts)
    if coverage < 0.25:
        return None  # not enough stable bottom-band text to call it burned-in

    lang = detect_lang(" ".join(hits))
    conf_label = "high" if coverage >= 0.6 else "medium" if coverage >= 0.4 else "low"
    return SourceInfo(
        kind="hardcoded",
        ref="",
        language=lang,
        confidence=coverage,
        needs_ai=True,
        detail=f"likely burned-in, conf≈{conf_label}",
    )


# -- rendering -----------------------------------------------------------
def render_report(report: AnalysisReport) -> str:
    from .langutil import name_of

    lines = [f"Analyzed {report.path}"]
    lines.append(f"  container={report.container}  duration={report.duration:.1f}s")
    if not report.sources:
        lines.append("  No usable input sources detected.")
        return "\n".join(lines)
    lines.append("Detected input sources:")
    for i, s in enumerate(report.sources, 1):
        lines.append(f"  [{i}] {s.label()}  lang={name_of(s.language)}")
    return "\n".join(lines)
