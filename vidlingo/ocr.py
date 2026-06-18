"""OCR: Tesseract first, vision-LLM fallback for low-confidence frames."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pytesseract
from PIL import Image

from .config import Config
from .frames import Frame
from .llm import LLM
from .models import Segment

VISION_PROMPT = (
    "Read ONLY the subtitle/caption text visible in this video frame. "
    "Return the exact text with no quotes, no translation, no commentary. "
    "If there is no caption text, return an empty string."
)


def crop_subtitle_band(image_path: str | Path, band: float = 0.25) -> Image.Image:
    """Crop the bottom `band` fraction of a frame where subtitles usually sit."""
    img = Image.open(image_path)
    w, h = img.size
    top = int(h * (1.0 - band))
    return img.crop((0, top, w, h))


def tesseract_text(image: Image.Image, langs: list[str]) -> tuple[str, float]:
    """Return (text, mean_confidence 0..100) from Tesseract."""
    lang = "+".join(langs) if langs else "eng"
    data = pytesseract.image_to_data(image, lang=lang, output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for txt, conf in zip(data["text"], data["conf"]):
        txt = (txt or "").strip()
        try:
            c = float(conf)
        except (TypeError, ValueError):
            c = -1.0
        if txt and c >= 0:
            words.append(txt)
            confs.append(c)
    text = " ".join(words).strip()
    mean_conf = sum(confs) / len(confs) if confs else 0.0
    return text, mean_conf


def quick_ocr_sample(frames: list[Frame], langs: list[str], band: float = 0.25) -> list[str]:
    """Cheap Tesseract pass over sample frames (used by Stage-0 detection)."""
    out = []
    for fr in frames:
        try:
            img = crop_subtitle_band(fr.path, band)
            text, _ = tesseract_text(img, langs)
        except Exception:
            text = ""
        out.append(text)
    return out


def ocr_frames(
    frames: list[Frame],
    config: Config,
    llm: Optional[LLM] = None,
) -> list[Segment]:
    """OCR a list of frames into timed segments with Tesseract + vision fallback.

    Consecutive frames with the same text are grouped into one segment spanning
    their timestamps.
    """
    langs = config.get("ocr", "tesseract_langs", default=["eng"])
    threshold = config.get("ocr", "confidence_threshold", default=70)
    band = config.get("ocr", "subtitle_band", default=0.25)

    raw: list[tuple[float, str, float]] = []  # (timestamp, text, conf 0..1)
    for fr in frames:
        try:
            img = crop_subtitle_band(fr.path, band)
            text, conf = tesseract_text(img, langs)
        except Exception:
            text, conf = "", 0.0

        if conf < threshold and llm is not None:
            try:
                vtext = llm.vision_ocr(fr.path, VISION_PROMPT).strip()
                if vtext:
                    text, conf = vtext, 90.0
            except Exception:
                pass

        text = text.strip()
        if text:
            raw.append((fr.timestamp, text, min(conf / 100.0, 1.0)))

    return _group_consecutive(raw)


def _group_consecutive(raw: list[tuple[float, str, float]]) -> list[Segment]:
    segments: list[Segment] = []
    raw.sort(key=lambda r: r[0])
    i = 0
    while i < len(raw):
        ts, text, conf = raw[i]
        j = i + 1
        end = ts
        while j < len(raw) and _norm(raw[j][1]) == _norm(text):
            end = raw[j][0]
            j += 1
        # Give the segment a sensible minimum duration.
        if end <= ts:
            end = ts + 2.0
        segments.append(
            Segment(start=ts, end=end + 1.5, text=text, source="hardcoded", confidence=conf)
        )
        i = j
    return segments


def _norm(s: str) -> str:
    return " ".join(s.lower().split())
