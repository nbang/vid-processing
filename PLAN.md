# vidlingo — Implementation Plan

A Python CLI that extracts text from a video (from existing subtitles, audio
speech, or hard-coded on-screen text), translates it to Vietnamese and/or
English with AI quality validation, and repackages it as sidecar `.srt` files
and/or soft-muxed subtitle streams.

---

## 1. Locked decisions

| Aspect | Choice |
|---|---|
| Runtime | Python 3.12 CLI |
| AI backend | OpenAI-compatible API, fully configurable (base URL, key, model per task) |
| Transcription | Whisper-compatible `/audio/transcriptions`, auto language detect |
| OCR | Tesseract first → vision-LLM fallback for low-confidence frames |
| Translation | Chat-completions endpoint; targets Vietnamese and/or English |
| QA | Second-pass LLM review with per-line scoring + retry |
| Stage 0 | Analyze video, detect available input sources + language |
| Source selection | Interactive menu OR `--source` flag; allow combining any two sources |
| Merge | Combined sources → single dedup'd timeline |
| Output | Sidecar `.srt` and/or soft-muxed subtitle stream; always keep original transcript |

### Input source types detected in Stage 0
- **Sidecar SRT** — same-basename `.srt`/`.ass` files in the folder.
- **Muxed subtitle stream** — `ffprobe` subtitle streams (subrip/ass/mov_text).
- **Muxed audio** — `ffprobe` audio streams (needs transcription).
- **Hardcoded (burned-in) subtitle** — heuristic frame-sampling + OCR.

### Defaults agreed
- Combination allowed for **any two** sources (not just audio+hardcoded).
- Audio language detected in Stage 0 via **one cheap Whisper call on a ~30s sample**.
- Merged lines stay **clean** (no `[speech]`/`[screen]` tag) by default.
- Mux container: `.mkv` (subrip); `.mp4` uses `mov_text`.

---

## 2. Architecture / pipeline

```
[0] ANALYZE & DETECT   ffprobe + dir scan + frame sampling → sources + languages → report
[1] SELECT SOURCE      interactive menu or --source; one source or combine two
[2] EXTRACT TEXT       srt→read · muxed sub→ffmpeg extract · audio→Whisper · hardcoded→OCR
[3] MERGE              if combined: time-sort + dedup overlaps → unified segments
[4] TRANSLATE          per target lang, batched with context
[5] QA REVIEW          second-pass score 1-5 + correction; retry below threshold
[6] PACKAGE            sidecar .srt + ffmpeg soft-sub mux + keep original transcript
```

Only the extractor needed for the chosen source runs — existing subtitle
sources cost **zero AI calls**.

---

## 3. Project layout

```
vid-processing/
├── PLAN.md
├── README.md
├── pyproject.toml
├── .env.example
├── config.example.yaml
├── vidlingo/
│   ├── __init__.py
│   ├── models.py        # Segment, TranslatedSegment, SourceInfo dataclasses
│   ├── config.py        # env + yaml load, validation, model routing
│   ├── llm.py           # shared OpenAI-compatible client (chat + audio)
│   ├── probe.py         # ffprobe wrapper → stream metadata
│   ├── analyze.py       # Stage 0: detect sources + languages, build report
│   ├── select.py        # Stage 1: interactive menu + --source/--output parsing
│   ├── audio.py         # extract/resample/sample audio via ffmpeg
│   ├── transcribe.py    # Whisper-compatible transcription → segments
│   ├── frames.py        # scene-change frame sampling via ffmpeg
│   ├── ocr.py           # tesseract + vision-LLM fallback → segments
│   ├── extract.py       # Stage 2 dispatcher: source → segments
│   ├── merge.py         # Stage 3: combine + dedup timelines
│   ├── translate.py     # Stage 4+5: translate + QA second pass
│   ├── srt.py           # SRT (de)serialize + timing helpers
│   ├── mux.py           # Stage 6: ffmpeg soft-subtitle muxing
│   └── cli.py           # entrypoint wiring all stages (typer)
└── tests/
    ├── test_srt.py
    ├── test_merge.py
    ├── test_select.py
    └── fixtures/
```

---

## 4. Data model (`models.py`)

```python
@dataclass Segment:        index, start, end, text, source, confidence, lang
@dataclass TranslatedSegment(Segment): translated, target_lang, qa_score, qa_notes
@dataclass SubStream:      index, codec, language, title
@dataclass SourceInfo:     kind(srt|sub|audio|hardcoded), ref(track idx/path),
                           language, confidence, needs_ai, detail
@dataclass AnalysisReport: path, container, sources[], duration
```

---

## 5. Implementation steps

### Step 1 — Scaffold
- `pyproject.toml`: deps `openai, pytesseract, Pillow, typer, pydantic,
  pyyaml, python-dotenv, srt, tenacity, lingua-language-detector`; console
  script `vidlingo = vidlingo.cli:app`.
- `.env.example`: `OPENAI_BASE_URL`, `OPENAI_API_KEY`.
- `config.example.yaml`: model routing + ocr/qa/scene tunables.
- `models.py`: dataclasses above.

### Step 2 — Core infra
- `config.py`: load `.env` + yaml, env interpolation, validation, defaults,
  model lookup per task (transcription/translation/qa/vision_ocr).
- `llm.py`: build `openai.OpenAI(base_url, api_key)`; helpers
  `chat(messages, model)` and `transcribe(file, model)`; `tenacity` retry
  with exponential backoff.
- `probe.py`: `ffprobe -show_streams -show_format -of json` → parsed streams;
  helpers `audio_streams()`, `subtitle_streams()`, `duration()`.

### Step 3 — Stage 0 analyze
- `analyze.py`:
  - scan folder for sidecar subs (same stem).
  - read subtitle/audio streams from probe.
  - hardcoded heuristic: sample ~8 frames (`frames.py`), OCR lower band, flag
    if stable text across ≥ half the frames; confidence = coverage ratio.
  - language: subtitle text → `lingua`; audio → 30s sample Whisper call;
    hardcoded → OCR sample text → `lingua`.
  - return `AnalysisReport`; `render_report()` prints the numbered table.

### Step 4 — Stage 1 select
- `select.py`:
  - `--source` grammar: `srt:<path|idx>`, `sub:<trackidx>`, `audio:<trackidx>`,
    `hardcoded`; combine two with `+` (e.g. `audio:1+hardcoded`).
  - interactive prompt listing detected sources when no flag given.
  - `--output` grammar: `srt`, `mux`, `both`.
  - `--to`: `vi`, `en`, `both`. `--yes` to skip prompts.
  - validate choices against the report.

### Step 5 — Stage 2 extraction
- `audio.py`: `ffmpeg -i in -ac 1 -ar 16000 -vn out.wav`; chunk long audio on
  silence (~10 min); `sample_clip(start, dur)` for Stage 0.
- `transcribe.py`: send wav(s) to Whisper endpoint with `verbose_json` →
  segment timings; auto-detected language captured.
- `frames.py`: `ffmpeg select='gt(scene,thr)'` + periodic fallback → PNGs with
  timestamps; crop helper for subtitle band.
- `ocr.py`: Tesseract per frame (configured langs) with confidence; below
  threshold → vision-LLM OCR on the frame; group consecutive identical text
  into timed segments.
- `extract.py`: dispatch chosen source(s) to the right extractor → `Segment[]`.
  Direct paths (srt read, `ffmpeg` subtitle stream extract) use **no AI**.

### Step 6 — Stage 3 merge
- `merge.py`: concat segment lists, sort by start; dedup when time overlap +
  text similarity (`difflib`/normalized) high; on conflict keep higher
  confidence. Re-index.

### Step 7 — Stages 4+5 translate + QA
- `translate.py`:
  - batch lines (with neighbor context) → chat model; strict JSON back.
  - QA second pass: separate prompt scores 1-5 + returns corrected text per
    line; lines `< qa.min_score` retried up to `qa.max_retries`, keep
    corrected. Collect a validation summary (avg score, retried count).

### Step 8 — Stage 6 package
- `srt.py`: build SRT via `srt` lib; write `name.<lang>.srt`; always write
  `name.<srclang>.orig.srt`.
- `mux.py`: `ffmpeg -i video -i a.srt -i b.srt -map ... -c copy -c:s
  srt|mov_text` with per-track `language` metadata → `name.subbed.<ext>`.

### Step 9 — CLI wiring
- `cli.py` (typer): commands
  - `analyze <video>` — Stage 0 report only (no AI).
  - `run <video> [--source ...] [--to ...] [--output ...] [--yes]` — full
    pipeline with interactive fallback.
  - `transcribe <video>` — extract source SRT only.
  - `translate <srt> --to ...` — translate an existing SRT.
- progress logging per stage; cost-relevant AI calls announced.

### Step 10 — Tests + docs
- unit: `test_srt` (round-trip/timing), `test_merge` (dedup/overlap),
  `test_select` (flag grammar parsing) — all offline, no API.
- `README.md`: install, config, usage examples.
- Verify: package imports, `vidlingo --help`, `vidlingo analyze` on a sample.

---

## 6. CLI surface (summary)

```bash
vidlingo analyze movie.mkv
vidlingo run movie.mkv                                  # fully interactive
vidlingo run movie.mkv --source audio:1+hardcoded --to vi --output both --yes
vidlingo run movie.mkv --source sub:3 --to en --output srt
vidlingo transcribe movie.mkv
vidlingo translate input.srt --to en
```

---

## 7. External dependencies
- System (already installed): `ffmpeg`, `ffprobe`, `tesseract`.
- Python: see Step 1.
- Tesseract language packs installed as needed (`tesseract-lang`).

---

## 8. Risks / notes
- Hardcoded-subtitle detection is heuristic (pixels, no metadata) — always
  reported with confidence, never assumed.
- Long videos chunked for audio and frame-deduped for OCR to stay within API
  limits and cost.
- All AI endpoints are OpenAI-compatible → works with OpenAI, Azure, Groq,
  local vLLM/Ollama, etc., purely via config.
```
