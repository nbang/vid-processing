"""ffprobe wrapper: parse container streams and format metadata."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .models import SubStream


class ProbeError(RuntimeError):
    pass


class Probe:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._data = self._run()

    def _run(self) -> dict:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            self.path,
        ]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except FileNotFoundError as e:
            raise ProbeError("ffprobe not found on PATH.") from e
        except subprocess.CalledProcessError as e:
            raise ProbeError(f"ffprobe failed: {e.stderr.strip()}") from e
        return json.loads(out.stdout)

    @property
    def duration(self) -> float:
        try:
            return float(self._data.get("format", {}).get("duration", 0.0))
        except (TypeError, ValueError):
            return 0.0

    @property
    def container(self) -> str:
        return self._data.get("format", {}).get("format_name", "")

    def _streams(self, codec_type: str) -> list[dict]:
        return [s for s in self._data.get("streams", []) if s.get("codec_type") == codec_type]

    def audio_streams(self) -> list[SubStream]:
        out = []
        for s in self._streams("audio"):
            tags = s.get("tags", {}) or {}
            out.append(
                SubStream(
                    index=s.get("index", 0),
                    kind="audio",
                    codec=s.get("codec_name", ""),
                    language=tags.get("language"),
                    title=tags.get("title"),
                )
            )
        return out

    def subtitle_streams(self) -> list[SubStream]:
        out = []
        for s in self._streams("subtitle"):
            tags = s.get("tags", {}) or {}
            out.append(
                SubStream(
                    index=s.get("index", 0),
                    kind="subtitle",
                    codec=s.get("codec_name", ""),
                    language=tags.get("language"),
                    title=tags.get("title"),
                )
            )
        return out

    def has_video(self) -> bool:
        return bool(self._streams("video"))
