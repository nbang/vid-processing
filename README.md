# vidlingo

Extract text from a video — from existing subtitles, spoken audio, or
hard-coded on-screen captions — translate it to **Vietnamese and/or English**
with AI quality validation, and repackage it as sidecar `.srt` files and/or
soft-muxed subtitle tracks.

The pipeline is **source-aware**: it analyzes the video first, shows you every
usable text source it found, and only spends AI calls on the source you pick.
Existing subtitle tracks cost zero AI.

## Pipeline

```
[0] Analyze   detect sources (sidecar srt · muxed sub · audio · hardcoded) + language
[1] Select    pick one source, or combine two (e.g. audio + hardcoded)
[2] Extract   srt/sub → read directly · audio → Whisper · hardcoded → OCR
[3] Merge     combined sources → single deduped timeline
[4] Translate → vi / en (batched, context-aware)
[5] QA        second-pass LLM review, scores 1-5, retries weak lines
[6] Package   sidecar .srt + soft-mux + kept original transcript
```

## Requirements

- Python ≥ 3.10
- `ffmpeg`, `ffprobe`, `tesseract` on `PATH` (plus tesseract language packs, e.g. `vie`, `eng`)
- An OpenAI-compatible API endpoint (OpenAI, Azure, Groq, local vLLM/Ollama, …)

## Install

```bash
pip install -e .
cp .env.example .env            # set OPENAI_BASE_URL / OPENAI_API_KEY
cp config.example.yaml config.yaml   # optional: tune models & thresholds
```

## Usage

```bash
# See what's inside (cheap; one short audio-sample call for language detection)
vidlingo analyze movie.mkv

# Fully interactive: pick source, target language, output format
vidlingo run movie.mkv

# Scripted, non-interactive
vidlingo run movie.mkv --source audio:1+hardcoded --to vi --output both --yes
vidlingo run movie.mkv --source sub:3 --to en --output srt

# Source SRT only (no translation)
vidlingo transcribe movie.mkv --source audio:1

# Translate an existing subtitle file
vidlingo translate movie.en.srt --to vi
```

### `--source` grammar

| Token | Meaning |
|---|---|
| `srt:<path-or-index>` | a sidecar subtitle file |
| `sub:<track-index>` | a muxed subtitle stream |
| `audio:<track-index>` | a muxed audio track (transcribed) |
| `hardcoded` | burned-in on-screen captions (OCR) |

Combine **two** with `+`, e.g. `audio:1+hardcoded`.

## Configuration

All models are configurable in `config.yaml` (`transcription`, `translation`,
`qa_review`, `vision_ocr`). OCR confidence threshold, scene-change sensitivity,
QA score threshold/retries, translation batch size, and mux container are all
tunable there.

## Output files

For `movie.mkv` translated to `vi`:

- `movie.<srclang>.orig.srt` — original-language transcript (always kept)
- `movie.vi.srt` — translation (when `srt`/`both` output)
- `movie.subbed.mkv` — video with soft subtitle track(s) (when `mux`/`both`)

## Tests

```bash
pytest          # offline unit tests (srt, merge, selection) — no API needed
```
