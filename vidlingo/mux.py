"""Stage 6: mux SRT files into the video as soft subtitle streams."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .langutil import to_iso2


def mux_subtitles(
    video: str | Path,
    srt_tracks: list[tuple[str, str]],  # (srt_path, iso2_lang)
    out: str | Path,
    container: str = "mkv",
) -> Path:
    """Embed each SRT as a selectable subtitle stream, copying A/V untouched.

    Uses `srt` codec for MKV and `mov_text` for MP4.
    """
    video, out = Path(video), Path(out)
    sub_codec = "mov_text" if container == "mp4" or out.suffix.lower() == ".mp4" else "srt"

    cmd = ["ffmpeg", "-y", "-i", str(video)]
    for srt_path, _ in srt_tracks:
        cmd += ["-i", str(srt_path)]

    # Map original streams, then each subtitle input.
    cmd += ["-map", "0"]
    for i, _ in enumerate(srt_tracks, start=1):
        cmd += ["-map", str(i)]

    cmd += ["-c", "copy", "-c:s", sub_codec]

    # Tag each new subtitle stream with its language.
    for i, (_, lang) in enumerate(srt_tracks):
        iso = to_iso2(lang) or "und"
        cmd += [f"-metadata:s:s:{i}", f"language={iso}"]

    cmd += [str(out)]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg mux failed: {e.stderr.strip()}") from e
    return out
