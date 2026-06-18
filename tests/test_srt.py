from vidlingo.models import Segment
from vidlingo.srt import parse_srt, segments_to_srt


def test_srt_roundtrip():
    segs = [
        Segment(start=0.0, end=2.5, text="Hello world"),
        Segment(start=3.0, end=5.0, text="Second line"),
    ]
    text = segments_to_srt(segs)
    assert "Hello world" in text
    assert "-->" in text

    parsed = parse_srt(text)
    assert len(parsed) == 2
    assert parsed[0].text == "Hello world"
    assert abs(parsed[0].start - 0.0) < 0.01
    assert abs(parsed[1].end - 5.0) < 0.01


def test_min_duration_enforced():
    segs = [Segment(start=1.0, end=1.0, text="x")]
    parsed = parse_srt(segments_to_srt(segs))
    assert parsed[0].end > parsed[0].start
