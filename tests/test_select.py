import pytest

from vidlingo.models import AnalysisReport, SourceInfo
from vidlingo.select import (
    SelectionError,
    parse_outputs,
    parse_source_flag,
    parse_targets,
)


def _report():
    return AnalysisReport(
        path="x.mkv",
        sources=[
            SourceInfo(kind="audio", ref="1", language="ja", needs_ai=True),
            SourceInfo(kind="sub", ref="3", language="en"),
            SourceInfo(kind="hardcoded", ref="", language="en", needs_ai=True),
        ],
    )


def test_parse_single_source():
    r = _report()
    out = parse_source_flag("sub:3", r)
    assert len(out) == 1 and out[0].kind == "sub" and out[0].ref == "3"


def test_parse_combined_source():
    r = _report()
    out = parse_source_flag("audio:1+hardcoded", r)
    assert [s.kind for s in out] == ["audio", "hardcoded"]


def test_too_many_sources():
    r = _report()
    with pytest.raises(SelectionError):
        parse_source_flag("audio:1+sub:3+hardcoded", r)


def test_missing_source():
    r = _report()
    with pytest.raises(SelectionError):
        parse_source_flag("sub:9", r)


def test_targets_both():
    assert parse_targets("both") == ["vi", "en"]
    assert parse_targets("vi") == ["vi"]
    with pytest.raises(SelectionError):
        parse_targets("fr")


def test_outputs():
    assert parse_outputs("both") == ["srt", "mux"]
    assert parse_outputs("srt,mux") == ["srt", "mux"]
    with pytest.raises(SelectionError):
        parse_outputs("pdf")
