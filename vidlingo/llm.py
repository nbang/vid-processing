"""Shared OpenAI-compatible client for chat, vision and audio transcription."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from .config import Config


class LLM:
    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(base_url=config.base_url, api_key=config.api_key)

    # -- chat ------------------------------------------------------------
    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=30))
    def chat(
        self,
        messages: list[dict[str, Any]],
        model: Optional[str] = None,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": model or self.config.model("translation"),
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""

    # -- vision (for OCR fallback) --------------------------------------
    def vision_ocr(self, image_path: str | Path, prompt: str) -> str:
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            }
        ]
        return self.chat(messages, model=self.config.model("vision_ocr"), temperature=0.0)

    # -- audio transcription --------------------------------------------
    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=30))
    def transcribe(
        self,
        audio_path: str | Path,
        model: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Any:
        """Return a verbose transcription object with segments + language."""
        kwargs: dict[str, Any] = {
            "model": model or self.config.model("transcription"),
            "response_format": "verbose_json",
        }
        if language:
            kwargs["language"] = language
        with open(audio_path, "rb") as fh:
            return self.client.audio.transcriptions.create(file=fh, **kwargs)
