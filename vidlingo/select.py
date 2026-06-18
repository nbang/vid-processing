"""Stage 1: choose source(s), target language(s) and output format(s).

Supports both interactive prompts and scriptable flags.

  --source  srt:<path|idx> | sub:<trackidx> | audio:<trackidx> | hardcoded
            combine two with '+'   e.g.  audio:1+hardcoded
  --to      vi | en | both
  --output  srt | mux | both
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .models import AnalysisReport, SourceInfo


class SelectionError(ValueError):
    pass


@dataclass
class Selection:
    sources: list[SourceInfo] = field(default_factory=list)
    targets: list[str] = field(default_factory=list)  # iso2: 'vi','en'
    outputs: list[str] = field(default_factory=list)  # 'srt','mux'


# -- source flag parsing -------------------------------------------------
def parse_source_token(token: str, report: AnalysisReport) -> SourceInfo:
    token = token.strip()
    if ":" in token:
        kind, _, ref = token.partition(":")
    else:
        kind, ref = token, ""
    kind = kind.strip().lower()

    if kind == "hardcoded":
        found = report.find("hardcoded")
        if not found:
            raise SelectionError("No hardcoded subtitle source was detected.")
        return found

    if kind == "srt":
        # ref may be an index into detected srt sources, or a path substring.
        srts = [s for s in report.sources if s.kind == "srt"]
        if ref.isdigit():
            idx = int(ref)
            match = report.find("srt", str(idx)) or _nth(srts, idx)
        else:
            match = next((s for s in srts if ref in s.ref), None)
        if not match:
            raise SelectionError(f"No sidecar subtitle matching '{ref}'.")
        return match

    if kind in ("sub", "audio"):
        match = report.find(kind, ref)
        if not match:
            raise SelectionError(f"No {kind} stream with track index {ref}.")
        return match

    raise SelectionError(f"Unknown source kind '{kind}'.")


def _nth(items: list, n: int) -> Optional[SourceInfo]:
    return items[n] if 0 <= n < len(items) else None


def parse_source_flag(flag: str, report: AnalysisReport) -> list[SourceInfo]:
    tokens = [t for t in flag.split("+") if t.strip()]
    if not tokens:
        raise SelectionError("Empty --source.")
    if len(tokens) > 2:
        raise SelectionError("At most two sources may be combined.")
    return [parse_source_token(t, report) for t in tokens]


# -- target / output flag parsing ---------------------------------------
def parse_targets(flag: str) -> list[str]:
    flag = flag.strip().lower()
    if flag == "both":
        return ["vi", "en"]
    out = []
    for t in flag.replace(",", " ").split():
        if t not in ("vi", "en"):
            raise SelectionError(f"Unsupported target language '{t}' (use vi/en/both).")
        out.append(t)
    if not out:
        raise SelectionError("No target language given.")
    return out


def parse_outputs(flag: str) -> list[str]:
    flag = flag.strip().lower()
    if flag == "both":
        return ["srt", "mux"]
    out = []
    for t in flag.replace(",", " ").split():
        if t not in ("srt", "mux"):
            raise SelectionError(f"Unknown output '{t}' (use srt/mux/both).")
        out.append(t)
    if not out:
        raise SelectionError("No output format given.")
    return out


# -- interactive prompts -------------------------------------------------
def interactive_sources(report: AnalysisReport) -> list[SourceInfo]:
    print(_render_choices(report))
    raw = input(
        'Choose source to translate (e.g. "2", or "1+3" to combine two): '
    ).strip()
    idxs = [p.strip() for p in raw.split("+") if p.strip()]
    if not idxs or len(idxs) > 2:
        raise SelectionError("Pick one source, or two joined with '+'.")
    chosen = []
    for s in idxs:
        if not s.isdigit() or not (1 <= int(s) <= len(report.sources)):
            raise SelectionError(f"Invalid choice '{s}'.")
        chosen.append(report.sources[int(s) - 1])
    return chosen


def interactive_targets() -> list[str]:
    raw = input("Translate to (vi/en/both): ").strip() or "vi"
    return parse_targets(raw)


def interactive_outputs() -> list[str]:
    raw = input("Output format (srt/mux/both): ").strip() or "srt"
    return parse_outputs(raw)


def _render_choices(report: AnalysisReport) -> str:
    from .langutil import name_of

    lines = ["Detected input sources:"]
    for i, s in enumerate(report.sources, 1):
        lines.append(f"  [{i}] {s.label()}  lang={name_of(s.language)}")
    return "\n".join(lines)


# -- top-level resolver --------------------------------------------------
def resolve_selection(
    report: AnalysisReport,
    source_flag: Optional[str],
    to_flag: Optional[str],
    output_flag: Optional[str],
    assume_yes: bool,
) -> Selection:
    if not report.sources:
        raise SelectionError("No input sources detected; nothing to translate.")

    if source_flag:
        sources = parse_source_flag(source_flag, report)
    elif assume_yes:
        sources = [report.sources[0]]  # default: first detected source
    else:
        sources = interactive_sources(report)

    if to_flag:
        targets = parse_targets(to_flag)
    elif assume_yes:
        targets = ["vi"]
    else:
        targets = interactive_targets()

    if output_flag:
        outputs = parse_outputs(output_flag)
    elif assume_yes:
        outputs = ["srt"]
    else:
        outputs = interactive_outputs()

    return Selection(sources=sources, targets=targets, outputs=outputs)
