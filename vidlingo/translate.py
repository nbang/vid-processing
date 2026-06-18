"""Stages 4+5: translate segments and run a second-pass QA review."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from .config import Config
from .langutil import name_of
from .llm import LLM
from .models import Segment, TranslatedSegment

TRANSLATE_SYSTEM = (
    "You are a professional subtitle translator. Translate each numbered line "
    "into {target}. Preserve meaning, tone and natural spoken phrasing. Keep "
    "lines concise for on-screen reading. Do NOT merge or split lines. "
    "Return ONLY a JSON object: {{\"lines\": [{{\"id\": <int>, \"text\": <string>}}]}}."
)

QA_SYSTEM = (
    "You are a bilingual subtitle quality reviewer. For each line you are given "
    "the source text and a candidate {target} translation. Score accuracy and "
    "fluency from 1 (poor) to 5 (excellent) and provide an improved translation. "
    "Return ONLY JSON: {{\"lines\": [{{\"id\": <int>, \"score\": <1-5>, "
    "\"text\": <improved translation>}}]}}."
)


@dataclass
class QAReport:
    target: str
    total: int = 0
    retried: int = 0
    scores: list[int] = field(default_factory=list)

    @property
    def avg_score(self) -> float:
        return sum(self.scores) / len(self.scores) if self.scores else 0.0


def translate_segments(
    segments: list[Segment],
    target_lang: str,
    config: Config,
    llm: LLM,
) -> tuple[list[TranslatedSegment], QAReport]:
    target_name = name_of(target_lang)
    batch_size = config.get("translate", "batch_size", default=40)
    min_score = config.get("qa", "min_score", default=4)
    max_retries = config.get("qa", "max_retries", default=2)

    translated: list[TranslatedSegment] = [
        TranslatedSegment(segment=s, target_lang=target_lang) for s in segments
    ]
    report = QAReport(target=target_lang, total=len(segments))

    for start in range(0, len(translated), batch_size):
        batch = translated[start : start + batch_size]
        _translate_batch(batch, target_name, config, llm)
        _qa_batch(batch, target_name, config, llm, min_score, max_retries, report)

    return translated, report


def _translate_batch(
    batch: list[TranslatedSegment], target_name: str, config: Config, llm: LLM
) -> None:
    payload = [{"id": i, "text": ts.segment.text} for i, ts in enumerate(batch)]
    messages = [
        {"role": "system", "content": TRANSLATE_SYSTEM.format(target=target_name)},
        {"role": "user", "content": json.dumps({"lines": payload}, ensure_ascii=False)},
    ]
    raw = llm.chat(messages, model=config.model("translation"), json_mode=True)
    mapping = _parse_lines(raw)
    for i, ts in enumerate(batch):
        ts.translated = mapping.get(i, ts.segment.text)


def _qa_batch(
    batch: list[TranslatedSegment],
    target_name: str,
    config: Config,
    llm: LLM,
    min_score: int,
    max_retries: int,
    report: QAReport,
) -> None:
    attempt = 0
    pending = list(range(len(batch)))
    while pending and attempt <= max_retries:
        payload = [
            {
                "id": i,
                "source": batch[i].segment.text,
                "candidate": batch[i].translated,
            }
            for i in pending
        ]
        messages = [
            {"role": "system", "content": QA_SYSTEM.format(target=target_name)},
            {"role": "user", "content": json.dumps({"lines": payload}, ensure_ascii=False)},
        ]
        raw = llm.chat(messages, model=config.model("qa_review"), json_mode=True)
        reviews = _parse_qa(raw)

        next_pending = []
        for i in pending:
            rev = reviews.get(i)
            if rev is None:
                continue
            score, improved = rev
            if improved:
                batch[i].translated = improved
            batch[i].qa_score = score
            if score < min_score and attempt < max_retries:
                next_pending.append(i)
                report.retried += 1
        pending = next_pending
        attempt += 1

    for ts in batch:
        report.scores.append(ts.qa_score if ts.qa_score is not None else min_score)


def _parse_lines(raw: str) -> dict[int, str]:
    out: dict[int, str] = {}
    data = _safe_json(raw)
    for ln in data.get("lines", []):
        try:
            out[int(ln["id"])] = str(ln["text"])
        except (KeyError, ValueError, TypeError):
            continue
    return out


def _parse_qa(raw: str) -> dict[int, tuple[int, Optional[str]]]:
    out: dict[int, tuple[int, Optional[str]]] = {}
    data = _safe_json(raw)
    for ln in data.get("lines", []):
        try:
            i = int(ln["id"])
            score = int(ln.get("score", 3))
            text = ln.get("text")
            out[i] = (max(1, min(5, score)), str(text) if text else None)
        except (KeyError, ValueError, TypeError):
            continue
    return out


def _safe_json(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{") :] if "{" in raw else raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Best-effort: find the outermost JSON object.
        s, e = raw.find("{"), raw.rfind("}")
        if s != -1 and e != -1:
            try:
                return json.loads(raw[s : e + 1])
            except json.JSONDecodeError:
                pass
    return {}


def to_segments(translated: list[TranslatedSegment]) -> list[Segment]:
    """Project translated text back onto Segment objects for SRT writing."""
    out = []
    for ts in translated:
        out.append(
            Segment(
                start=ts.start,
                end=ts.end,
                text=ts.translated,
                source=ts.segment.source,
                index=ts.segment.index,
                lang=ts.target_lang,
            )
        )
    return out
