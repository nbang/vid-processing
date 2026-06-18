from vidlingo.merge import merge_segments
from vidlingo.models import Segment


def test_merge_sorts_and_indexes():
    a = [Segment(start=5.0, end=6.0, text="late")]
    b = [Segment(start=1.0, end=2.0, text="early")]
    out = merge_segments(a, b)
    assert [s.text for s in out] == ["early", "late"]
    assert [s.index for s in out] == [1, 2]


def test_merge_dedupes_overlapping_duplicates():
    speech = [Segment(start=1.0, end=3.0, text="Hello there", source="audio", confidence=0.9)]
    screen = [Segment(start=1.2, end=3.1, text="hello there", source="hardcoded", confidence=0.5)]
    out = merge_segments(speech, screen)
    assert len(out) == 1
    # Higher-confidence (audio) text is kept.
    assert out[0].text == "Hello there"


def test_merge_keeps_distinct_lines():
    a = [Segment(start=1.0, end=2.0, text="one", confidence=0.9)]
    b = [Segment(start=1.1, end=2.1, text="completely different", confidence=0.9)]
    out = merge_segments(a, b)
    assert len(out) == 2
