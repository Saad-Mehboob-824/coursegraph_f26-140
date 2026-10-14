import numpy as np
import pytest
from contracts import SegmentKind, Transcript, TranscriptChunk
from modules.compiler.stage import PipelineContext, get_stage
from modules.compiler.stages.segment import embedding_drop as seg

TOPICS = ["array", "linked list", "stack"]


def fake_embed(texts, model, device):
    """One axis per topic word, so similarity drops exactly where the topic changes."""
    rows = []
    for t in texts:
        v = np.array([1.0 if w in t.lower() else 0.0 for w in TOPICS] + [0.05])
        rows.append(v / np.linalg.norm(v))
    return np.array(rows)


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    monkeypatch.setattr(seg, "embed", fake_embed)


def lecture(video_id="v1", topics=TOPICS, per_topic=8, seconds=15.0, opener=None, punct=True):
    """`per_topic` sentences of `seconds` each about each topic, one chunk per sentence."""
    chunks, t = [], 0.0
    lines = [opener] if opener else []
    for topic in topics:
        lines += [f"Here is fact {i} about the {topic} we study" for i in range(per_topic)]
    for line in lines:
        text = line + ("." if punct else "")
        chunks.append(TranscriptChunk(start=t, end=t + seconds, text=text))
        t += seconds
    return Transcript(video_id=video_id, source="captions", chunks=chunks)


def segment(transcripts, **params):
    params = {"min_seconds": 60, "max_seconds": 360, **params}
    ctx = PipelineContext(run_dir=None, params=params)
    return get_stage("segment.embedding_drop").run(ctx, transcripts=transcripts)


def test_cuts_where_the_topic_changes():
    out = segment([lecture()])
    assert [(s.start, s.end) for s in out] == [(0, 120), (120, 240), (240, 360)]
    assert [s.id for s in out] == ["v1-s1", "v1-s2", "v1-s3"]
    assert "linked list" in out[1].text and "array" not in out[1].text


def test_segments_cover_the_video_without_gaps():
    out = segment([lecture(), lecture("v2", topics=["stack", "array"])])
    for a, b in zip(out, out[1:]):
        if a.video_id == b.video_id:
            assert a.end == b.start
    assert {s.video_id for s in out} == {"v1", "v2"}


def test_short_topics_merge_up_to_min_length():
    out = segment([lecture(per_topic=3)], min_seconds=60)        # 45 s per topic
    assert all(s.end - s.start >= 60 for s in out)
    assert len(out) < 3


def test_long_segment_is_split_at_max_length():
    out = segment([lecture(topics=["array"], per_topic=40)], max_seconds=200)   # 600 s
    assert len(out) >= 3 and all(s.end - s.start <= 200 for s in out)
    assert all(s.end - s.start >= 60 for s in out)


def test_recap_and_preview_tagged_by_opening_cue():
    recap = lecture(opener="Last time we looked at the array")
    preview = lecture("v2", topics=["stack"], opener="Next week we will look at the stack")
    out = segment([recap, preview])
    assert out[0].kind == SegmentKind.recap
    assert out[-1].kind == SegmentKind.preview
    assert out[1].kind == SegmentKind.lecture


def test_unpunctuated_captions_fall_back_to_word_windows():
    t = lecture(punct=False)
    sents = seg.sentences_of(t, unit_words=10)
    assert all(len(s.text.split()) <= 10 for s in sents)
    assert len(sents) > len(t.chunks) // 2
    assert len(segment([t], unit_words=10)) == 3


def test_punctuated_text_splits_into_sentences_with_times():
    t = Transcript(video_id="v", source="captions", chunks=[
        TranscriptChunk(start=0, end=10, text="An array is contiguous. A list is not."),
        TranscriptChunk(start=10, end=20, text="Both hold values.")])
    sents = seg.sentences_of(t)
    assert [s.text for s in sents] == ["An array is contiguous.", "A list is not.", "Both hold values."]
    assert sents[0].start == 0 and 5 < sents[1].start < 7 and sents[2].start == 10


def test_threshold_zero_means_no_topic_cuts():
    out = segment([lecture()], threshold=0.0, max_seconds=1000)
    assert len(out) == 1 and out[0].end == 360
