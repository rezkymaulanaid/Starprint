from captions import (
    build_ass,
    build_srt,
    format_ass_time,
    format_srt_time,
    group_words,
    write_ass,
    write_srt,
)


def make_words(count=12, start=0.0, step=0.42):
    words = []
    for i in range(count):
        begin = start + i * step
        words.append({"word": f"word{i}", "start": begin, "end": begin + step - 0.05})
    return words


def test_srt_time_format():
    assert format_srt_time(0) == "00:00:00,000"
    assert format_srt_time(3661.5) == "01:01:01,500"


def test_ass_time_format():
    assert format_ass_time(0) == "0:00:00.00"
    assert format_ass_time(61.25) == "0:01:01.25"


def test_group_words_splits_on_gap():
    words = make_words(4)
    words[2]["start"] += 2.0
    words[2]["end"] += 2.0
    words[3]["start"] += 2.0
    words[3]["end"] += 2.0
    cues = group_words(words, max_gap=0.7)
    assert len(cues) == 2
    assert len(cues[0]) == 2


def test_group_words_respects_max_words():
    cues = group_words(make_words(10), max_words=3)
    assert [len(c) for c in cues] == [3, 3, 3, 1]


def test_build_srt_contains_cues_and_timestamps():
    text = build_srt(make_words(5))
    assert text.startswith("1\n00:00:00,000 -->")
    assert "word0 word1" in text
    assert text.endswith("\n")


def test_build_ass_has_header_karaoke_and_bold_style():
    text = build_ass(make_words(6), width=1080, height=1920)
    assert "PlayResX: 1080" in text
    assert "PlayResY: 1920" in text
    assert "Style: Starprint,Inter," in text
    assert "{\\kf" in text
    assert text.count("Dialogue:") >= 2


def test_write_caption_files(tmp_path):
    words = make_words(4)
    srt = write_srt(words, tmp_path / "a.srt")
    ass = write_ass(words, tmp_path / "a.ass", width=1080, height=1920)
    assert srt.exists() and ass.exists()
    assert "Dialogue:" in ass.read_text(encoding="utf-8")
