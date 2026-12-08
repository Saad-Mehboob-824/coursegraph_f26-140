"""Segmentation and chunking on the real Neso transcripts, no model."""
import json
from pathlib import Path
import pytest
from contracts import Segment, Transcript, TranscriptChunk
from modules.compiler.stage import PipelineContext, get_stage
from modules.compiler.stages.chunk.lines import chunk_lines, segment_lines
from modules.compiler.stages.segment.sentences import sentences_of, timed_words
from modules.compiler.stages.segment.sentence_windows import partition
from modules.compiler.stages.transcribe.fixture import load_transcript_file

VIDEO = Path("fixtures/courses/neso_linked_list/transcripts/YrwAuv0n1Wk.json")


@pytest.fixture(scope="module")
def transcript():
    return load_transcript_file(VIDEO, "YrwAuv0n1Wk")


def test_timed_words_follow_the_transcript_chunks(transcript):
    words = timed_words(transcript)
    assert words[0][1] == transcript.chunks[0].start
    assert all(a <= b for _, a, b, _ in words)
    assert all(words[i][1] <= words[i + 1][1] for i in range(len(words) - 1))


def test_sentences_carry_pauses(transcript):
    sents = sentences_of(transcript)
    assert len(sents) > 100 and all(s.words > 0 for s in sents)
    assert all(s.gap_before >= 0 for s in sents) and sents[0].gap_before == 0
    assert all(sents[i].end <= sents[i + 1].start + 0.01 for i in range(len(sents) - 1))


def test_sentence_windows_respect_bounds_and_are_deterministic(transcript, tmp_path):
    stage = get_stage("segment.sentence_windows")
    params = {"target_seconds": 150, "min_seconds": 60, "max_seconds": 300}
    a = stage.run(PipelineContext(run_dir=tmp_path, params=params), transcripts=[transcript])
    b = stage.run(PipelineContext(run_dir=tmp_path, params=params), transcripts=[transcript])
    assert [s.model_dump() for s in a] == [s.model_dump() for s in b]
    lens = [s.end - s.start for s in a]
    assert all(60 <= L <= 300 for L in lens[:-1]) and lens[-1] <= 300
    assert a[0].start == transcript.chunks[0].start and abs(a[-1].end - transcript.chunks[-1].end) < 1
    assert all(a[i].end == a[i + 1].start for i in range(len(a) - 1))     # no gaps between segments
    assert all(s.cut_reason for s in a) and a[0].cut_reason == "start"
    assert [s.index for s in a] == list(range(1, len(a) + 1))
    assert (tmp_path / "00_segment.cuts.json").exists()


def test_partition_prefers_pauses():
    chunks = [TranscriptChunk(start=i * 10, end=i * 10 + 9, text="Word " * 20 + ".") for i in range(20)]
    chunks[10] = TranscriptChunk(start=104, end=109, text="Now we move on to something else.")
    t = Transcript(video_id="v", source="fixture", chunks=chunks)
    sents = sentences_of(t)
    cuts = partition(sents, 100, 40, 160, 2.0, ("now we",))
    assert any("pause" in why and "cue" in why for _, why in cuts)


def test_embedding_drop_runs_with_the_hashing_embedder(transcript, tmp_path):
    stage = get_stage("segment.embedding_drop")
    out = stage.run(PipelineContext(run_dir=tmp_path, params={"embedder": "hashing", "threshold": 0.3}),
                    transcripts=[transcript])
    assert len(out) >= 3 and all(60 <= s.end - s.start for s in out[:-1])
    assert all(s.cut_reason for s in out)


def test_chunks_cap_words_and_overlap(transcript, tmp_path):
    segs = get_stage("segment.sentence_windows").run(PipelineContext(run_dir=tmp_path), transcripts=[transcript])
    chunks = get_stage("chunk.lines").run(PipelineContext(run_dir=tmp_path, params={"max_words": 120, "overlap_lines": 2}),
                                          segments=segs, transcripts=[transcript])
    assert len(chunks) > len(segs)
    for c in chunks:
        assert len(c.text.split()) <= 120 or len(c.lines) == 1
        assert [l.n for l in c.lines] == list(range(1, len(c.lines) + 1))
        assert all(c.lines[i].start <= c.lines[i + 1].start for i in range(len(c.lines) - 1))
        seg = next(s for s in segs if s.id == c.segment_id)
        assert seg.start - 0.6 <= c.start and c.end <= seg.end + 0.6
    by_seg = {}
    for c in chunks:
        by_seg.setdefault(c.segment_id, []).append(c)
    multi = next(cs for cs in by_seg.values() if len(cs) > 1)
    assert multi[1].overlap_lines == 2
    assert multi[1].lines[0].text == multi[0].lines[-2].text         # the shared lines are the same text


def test_lines_fall_back_when_segment_text_is_not_in_the_transcript():
    seg = Segment(id="x-s1", video_id="x", start=0, end=10, text="one two three four five")
    lines = segment_lines(seg, [], True, 20, 35)
    assert len(lines) == 1 and lines[0].start == 0 and lines[0].end == 10
    chunks = chunk_lines(seg, lines, 250, 2)
    assert chunks[0].id == "x-s1-c1" and chunks[0].text == seg.text
