"""Configuration loading: .env + YAML with env interpolation and defaults."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

_ENV_PATTERN = re.compile(r"\$\{([^}^{]+)\}")

DEFAULTS: dict[str, Any] = {
    "api": {"base_url": "https://api.openai.com/v1", "api_key": ""},
    "models": {
        "transcription": "whisper-1",
        "translation": "gpt-4o",
        "qa_review": "gpt-4o",
        "vision_ocr": "gpt-4o-mini",
    },
    "ocr": {
        "tesseract_langs": ["eng"],
        "confidence_threshold": 70,
        "scene_threshold": 0.4,
        "subtitle_band": 0.25,
    },
    "audio": {"sample_seconds": 30, "chunk_seconds": 600},
    "qa": {"min_score": 4, "max_retries": 2},
    "translate": {"batch_size": 40, "context_lines": 2},
    "mux": {"default_container": "mkv"},
}


def _interpolate(value: Any) -> Any:
    if isinstance(value, str):
        def repl(m: re.Match) -> str:
            return os.environ.get(m.group(1), "")

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _interpolate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v) for v in value]
    return value


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class Config:
    """Merged configuration with convenience accessors."""

    def __init__(self, data: dict[str, Any]):
        self.data = data

    # -- accessors -------------------------------------------------------
    @property
    def base_url(self) -> str:
        return self.data["api"]["base_url"]

    @property
    def api_key(self) -> str:
        return self.data["api"]["api_key"]

    def model(self, task: str) -> str:
        return self.data["models"][task]

    def get(self, *path: str, default: Any = None) -> Any:
        node: Any = self.data
        for p in path:
            if not isinstance(node, dict) or p not in node:
                return default
            node = node[p]
        return node

    def validate(self) -> None:
        if not self.api_key:
            raise ConfigError(
                "No API key. Set OPENAI_API_KEY in your environment or .env, "
                "or api.api_key in the config file."
            )
        if not self.base_url:
            raise ConfigError("api.base_url is required.")


class ConfigError(RuntimeError):
    pass


def load_config(config_path: str | os.PathLike | None = None) -> Config:
    """Load .env then YAML config, interpolate env vars, merge over defaults."""
    load_dotenv()

    data = dict(DEFAULTS)

    # Locate a config file: explicit path, else ./config.yaml if present.
    path: Path | None = None
    if config_path:
        path = Path(config_path)
    elif Path("config.yaml").exists():
        path = Path("config.yaml")

    if path:
        if not path.exists():
            raise ConfigError(f"Config file not found: {path}")
        loaded = yaml.safe_load(path.read_text()) or {}
        data = _deep_merge(data, loaded)

    # Env vars always win for credentials if set.
    data = _interpolate(data)
    if os.environ.get("OPENAI_BASE_URL"):
        data["api"]["base_url"] = os.environ["OPENAI_BASE_URL"]
    if os.environ.get("OPENAI_API_KEY"):
        data["api"]["api_key"] = os.environ["OPENAI_API_KEY"]

    return Config(data)
