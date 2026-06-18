"""Frame sampling via ffmpeg for OCR and hardcoded-subtitle detection."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Frame:
    path: Path
    timestamp: float  # seconds


def _run(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg failed: {e.stderr.strip()}") from e
    return r.stderr


def sample_uniform(
    video: str | Path, out_dir: str | Path, count: int = 8, duration: float | None = None
) -> list[Frame]:
    """Grab `count` frames spread evenly across the video (for Stage-0 probing)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not duration or duration <= 0:
        duration = 60.0
    step = max(duration / (count + 1), 0.5)
    frames: list[Frame] = []
    for i in range(1, count + 1):
        ts = step * i
        path = out_dir / f"u_{i:03d}.png"
        _run(["ffmpeg", "-y", "-ss", str(ts), "-i", str(video), "-frames:v", "1", str(path)])
        if path.exists():
            frames.append(Frame(path=path, timestamp=ts))
    return frames


def sample_scene(
    video: str | Path,
    out_dir: str | Path,
    scene_threshold: float = 0.4,
    fps_fallback: float = 0.5,
) -> list[Frame]:
    """Extract scene-change frames; timestamps embedded in filenames.

    Uses ffmpeg `select='gt(scene,thr)'` plus the showinfo filter to recover
    presentation timestamps from stderr.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "s_%05d.png")
    vf = f"select='gt(scene,{scene_threshold})',showinfo"
    stderr = _run(
        ["ffmpeg", "-y", "-i", str(video), "-vf", vf, "-vsync", "vfr", pattern]
    )
    times = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", stderr)]
    files = sorted(out_dir.glob("s_*.png"))

    frames: list[Frame] = []
    for i, f in enumerate(files):
        ts = times[i] if i < len(times) else (i / fps_fallback)
        frames.append(Frame(path=f, timestamp=ts))

    if not frames:
        # No scene changes detected; fall back to a uniform low-fps grab.
        pattern2 = str(out_dir / "f_%05d.png")
        stderr = _run(
            ["ffmpeg", "-y", "-i", str(video), "-vf", f"fps={fps_fallback},showinfo", pattern2]
        )
        times = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", stderr)]
        for i, f in enumerate(sorted(out_dir.glob("f_*.png"))):
            ts = times[i] if i < len(times) else (i / fps_fallback)
            frames.append(Frame(path=f, timestamp=ts))
    return frames
