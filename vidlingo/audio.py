"""Audio extraction and chunking via ffmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path


def _run(cmd: list[str]) -> None:
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg failed: {e.stderr.strip()}") from e


def extract_wav(video: str | Path, out: str | Path, stream_index: int | None = None) -> Path:
    """Extract full audio as 16kHz mono WAV (Whisper-friendly)."""
    out = Path(out)
    cmd = ["ffmpeg", "-y", "-i", str(video)]
    if stream_index is not None:
        cmd += ["-map", f"0:{stream_index}"]
    else:
        cmd += ["-vn"]
    cmd += ["-ac", "1", "-ar", "16000", str(out)]
    _run(cmd)
    return out


def sample_clip(
    video: str | Path,
    out: str | Path,
    start: float = 0.0,
    duration: float = 30.0,
    stream_index: int | None = None,
) -> Path:
    """Extract a short audio sample for language detection."""
    out = Path(out)
    cmd = ["ffmpeg", "-y", "-ss", str(start), "-t", str(duration), "-i", str(video)]
    if stream_index is not None:
        cmd += ["-map", f"0:{stream_index}"]
    else:
        cmd += ["-vn"]
    cmd += ["-ac", "1", "-ar", "16000", str(out)]
    _run(cmd)
    return out


def chunk_wav(wav: str | Path, out_dir: str | Path, chunk_seconds: int = 600) -> list[Path]:
    """Split a WAV into fixed-length chunks. Returns chunk paths in order."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "chunk_%04d.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(wav),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-ac",
        "1",
        "-ar",
        "16000",
        pattern,
    ]
    _run(cmd)
    return sorted(out_dir.glob("chunk_*.wav"))
