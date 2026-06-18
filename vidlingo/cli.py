"""vidlingo command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from . import analyze as analyze_mod
from . import extract as extract_mod
from . import merge as merge_mod
from . import mux as mux_mod
from . import select as select_mod
from . import srt as srt_mod
from . import translate as translate_mod
from .config import ConfigError, load_config
from .langutil import name_of, to_iso2
from .llm import LLM
from .models import Segment

app = typer.Typer(
    add_completion=False,
    help="Extract, translate (vi/en) and repackage video subtitles.",
    no_args_is_help=True,
)


def _echo(msg: str) -> None:
    typer.echo(msg)


def _err(msg: str) -> None:
    typer.secho(msg, fg=typer.colors.RED, err=True)


def _load(config_path: Optional[str], need_ai: bool) -> tuple:
    cfg = load_config(config_path)
    llm = None
    if need_ai:
        try:
            cfg.validate()
            llm = LLM(cfg)
        except ConfigError as e:
            _err(str(e))
            raise typer.Exit(2)
    return cfg, llm


# -- analyze -------------------------------------------------------------
@app.command()
def analyze(
    video: str = typer.Argument(..., help="Path to the video file."),
    config: Optional[str] = typer.Option(None, "--config", help="Config YAML path."),
    no_audio_lang: bool = typer.Option(
        False, "--no-audio-lang", help="Skip the Whisper sample call for audio language."
    ),
):
    """Stage 0 only: detect input sources and languages (cheap; one short AI call)."""
    if not Path(video).exists():
        _err(f"File not found: {video}")
        raise typer.Exit(2)
    cfg = load_config(config)
    llm = None
    if not no_audio_lang:
        try:
            cfg.validate()
            llm = LLM(cfg)
        except ConfigError:
            _echo("(no API key — skipping audio language sampling)")
    report = analyze_mod.analyze(video, cfg, llm, detect_audio_lang=not no_audio_lang)
    _echo(analyze_mod.render_report(report))


# -- run -----------------------------------------------------------------
@app.command()
def run(
    video: str = typer.Argument(..., help="Path to the video file."),
    source: Optional[str] = typer.Option(
        None, "--source", help="srt:<p|i> | sub:<i> | audio:<i> | hardcoded ; combine with '+'."
    ),
    to: Optional[str] = typer.Option(None, "--to", help="vi | en | both."),
    output: Optional[str] = typer.Option(None, "--output", help="srt | mux | both."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip prompts; use defaults."),
    config: Optional[str] = typer.Option(None, "--config", help="Config YAML path."),
):
    """Full pipeline: analyze → select → extract → merge → translate → package."""
    vpath = Path(video)
    if not vpath.exists():
        _err(f"File not found: {video}")
        raise typer.Exit(2)

    cfg, llm = _load(config, need_ai=True)

    _echo(f"Analyzing {video} …")
    report = analyze_mod.analyze(video, cfg, llm)
    _echo(analyze_mod.render_report(report))

    try:
        sel = select_mod.resolve_selection(report, source, to, output, yes)
    except select_mod.SelectionError as e:
        _err(str(e))
        raise typer.Exit(2)

    _echo(
        "\nSelected: "
        + " + ".join(s.label() for s in sel.sources)
        + f"  →  {', '.join(name_of(t) for t in sel.targets)}"
        + f"  [{', '.join(sel.outputs)}]"
    )

    # -- Stage 2: extract each chosen source -----------------------------
    seg_lists: list[list[Segment]] = []
    for s in sel.sources:
        _echo(f"Extracting from {s.kind} {s.ref or ''} …".rstrip())
        seg_lists.append(extract_mod.extract_source(video, s, cfg, llm))

    # -- Stage 3: merge --------------------------------------------------
    segments = merge_mod.merge_segments(*seg_lists)
    if not segments:
        _err("No text extracted from the selected source(s).")
        raise typer.Exit(1)
    _echo(f"Extracted {len(segments)} lines.")

    # Source language (best guess) for naming the original transcript.
    src_lang = next((s.language for s in sel.sources if s.language), None) or "src"

    # Always keep the original transcript.
    orig_path = vpath.with_suffix(f".{src_lang}.orig.srt")
    srt_mod.write_srt(segments, orig_path)
    _echo(f"  wrote {orig_path.name}")

    # -- Stages 4+5: translate + QA per target ---------------------------
    written_srts: list[tuple[str, str]] = []  # (path, iso2)
    for target in sel.targets:
        _echo(f"Translating → {name_of(target)} (with QA review) …")
        translated, qa = translate_mod.translate_segments(segments, target, cfg, llm)
        out_segs = translate_mod.to_segments(translated)
        srt_path = vpath.with_suffix(f".{target}.srt")
        srt_mod.write_srt(out_segs, srt_path)
        written_srts.append((str(srt_path), target))
        _echo(
            f"  wrote {srt_path.name}  "
            f"(avg QA {qa.avg_score:.2f}/5, {qa.retried} line(s) retried)"
        )

    # -- Stage 6: mux ----------------------------------------------------
    if "mux" in sel.outputs:
        container = "mp4" if vpath.suffix.lower() == ".mp4" else cfg.get(
            "mux", "default_container", default="mkv"
        )
        out_path = vpath.with_name(f"{vpath.stem}.subbed.{container}")
        _echo(f"Muxing {len(written_srts)} subtitle track(s) → {out_path.name} …")
        try:
            mux_mod.mux_subtitles(video, written_srts, out_path, container=container)
            _echo(f"  wrote {out_path.name}")
        except RuntimeError as e:
            _err(str(e))

    if "srt" not in sel.outputs:
        # User wanted mux-only: clean up sidecar SRTs (keep original transcript).
        for p, _ in written_srts:
            Path(p).unlink(missing_ok=True)

    _echo("\nDone.")


# -- transcribe (source SRT only) ---------------------------------------
@app.command()
def transcribe(
    video: str = typer.Argument(...),
    source: Optional[str] = typer.Option(None, "--source", help="Source selector."),
    config: Optional[str] = typer.Option(None, "--config"),
):
    """Extract text from the chosen source and write a source-language SRT only."""
    vpath = Path(video)
    if not vpath.exists():
        _err(f"File not found: {video}")
        raise typer.Exit(2)
    cfg, llm = _load(config, need_ai=True)
    report = analyze_mod.analyze(video, cfg, llm)
    _echo(analyze_mod.render_report(report))
    try:
        sources = (
            select_mod.parse_source_flag(source, report)
            if source
            else select_mod.interactive_sources(report)
        )
    except select_mod.SelectionError as e:
        _err(str(e))
        raise typer.Exit(2)
    seg_lists = [extract_mod.extract_source(video, s, cfg, llm) for s in sources]
    segments = merge_mod.merge_segments(*seg_lists)
    out = vpath.with_suffix(".source.srt")
    srt_mod.write_srt(segments, out)
    _echo(f"Wrote {out} ({len(segments)} lines).")


# -- translate an existing SRT ------------------------------------------
@app.command("translate")
def translate_cmd(
    srt_file: str = typer.Argument(..., help="Existing .srt file."),
    to: str = typer.Option("vi", "--to", help="vi | en | both."),
    config: Optional[str] = typer.Option(None, "--config"),
):
    """Translate an existing SRT file (with QA review)."""
    spath = Path(srt_file)
    if not spath.exists():
        _err(f"File not found: {srt_file}")
        raise typer.Exit(2)
    cfg, llm = _load(config, need_ai=True)
    targets = select_mod.parse_targets(to)
    segments = srt_mod.read_srt(spath)
    for target in targets:
        _echo(f"Translating → {name_of(target)} …")
        translated, qa = translate_mod.translate_segments(segments, target, cfg, llm)
        out_segs = translate_mod.to_segments(translated)
        out = spath.with_suffix(f".{target}.srt")
        srt_mod.write_srt(out_segs, out)
        _echo(f"  wrote {out.name}  (avg QA {qa.avg_score:.2f}/5)")


if __name__ == "__main__":
    app()
