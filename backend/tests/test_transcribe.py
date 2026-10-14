import json
from pathlib import Path
import pytest
from contracts import Transcript, TranscriptChunk, Video
from modules.compiler.stage import PipelineContext, get_stage
from modules.compiler.stages.transcribe import whisper
from modules.compiler.stages.transcribe.terms import (apply_corrections, edit_distance,
                                                      find_corrections)

FIX = Path("fixtures/transcribe")
VIDEOS = [Video(id="manual00001", title="Shortest paths", position=0),
          Video(id="autocap0002", title="Negative edges", position=1),
          Video(id="nocaps00003", title="Heaps", position=2)]
TRACKS = {"manual00001": "captions_manual.json", "autocap0002": "captions_auto.json"}


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    """Captions, audio download and Whisper replaced by the saved replies; counts calls."""
    calls = {"captions": 0, "download": 0, "asr": 0}

    def fetch_captions(video_id, languages, accept_auto):
        calls["captions"] += 1
        name = TRACKS.get(video_id)
        track = json.loads((FIX / name).read_text()) if name else None
        if track and track["kind"] == "auto" and not accept_auto:
            return None
        return track

    def download_audio(video_id, dest):
        calls["download"] += 1
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "audio.m4a").write_bytes(b"fake")
        return dest / "audio.m4a"

    def asr(audio, model, device, compute_type, beam_size, language):
        calls["asr"] += 1
        assert (device, compute_type) == ("cpu", "int8")
        return json.loads((FIX / "asr_small.json").read_text())

    monkeypatch.setattr(whisper, "fetch_captions", fetch_captions)
    monkeypatch.setattr(whisper, "download_audio", download_audio)
    monkeypatch.setattr(whisper, "asr", asr)
    monkeypatch.setattr(whisper, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(whisper, "pick_device", lambda requested="auto": "cpu")
    return calls


def transcribe(tmp_path, **params):
    ctx = PipelineContext(run_dir=tmp_path, params=params)
    return get_stage("transcribe.captions_then_whisper").run(ctx, videos=VIDEOS), ctx


def test_captions_first_and_no_audio_without_the_flag(fakes, tmp_path):
    out, ctx = transcribe(tmp_path)
    assert [(t.video_id, t.source) for t in out] == [("manual00001", "captions"), ("autocap0002", "captions")]
    assert fakes["download"] == 0 and fakes["asr"] == 0
    assert any("nocaps00003" in line and "skipped" in line for line in ctx.log)


def test_whisper_when_audio_download_is_allowed(fakes, tmp_path):
    out, _ = transcribe(tmp_path, allow_audio_download=True)
    heaps = out[2]
    assert heaps.source == "asr" and heaps.chunks[0].text.startswith("A heap is a tree")
    assert (heaps.chunks[1].start, heaps.chunks[1].end) == (5.2, 11.0)
    assert fakes["download"] == 1 and fakes["asr"] == 1


def test_rerun_never_fetches_or_transcribes_twice(fakes, tmp_path):
    first, _ = transcribe(tmp_path, allow_audio_download=True)
    before = dict(fakes)
    again, _ = transcribe(tmp_path, allow_audio_download=True)
    assert again == first and fakes == before


def test_manual_only_when_auto_captions_are_refused(fakes, tmp_path):
    out, _ = transcribe(tmp_path, accept_auto_captions=False)
    assert [t.video_id for t in out] == ["manual00001"]


def test_auto_captions_are_cleaned_and_do_not_overlap(fakes, tmp_path):
    out, _ = transcribe(tmp_path, fix_terms=False)
    chunks = out[1].chunks
    assert all(c.end <= n.start for c, n in zip(chunks, chunks[1:]))
    texts = [c.text for c in chunks]
    assert "[Music]" not in " ".join(texts) and texts[0].startswith("last time")
    assert "it's slower" in texts[2] and texts[3] == "next week we see arrays of distances"


def test_blocked_captions_are_not_cached(fakes, monkeypatch, tmp_path):
    def blocked(*_):
        raise whisper.CaptionsUnavailable("RequestBlocked")
    monkeypatch.setattr(whisper, "fetch_captions", blocked)
    with pytest.raises(RuntimeError, match="YouTube blocked caption requests"):
        transcribe(tmp_path)
    assert not list((tmp_path / "cache").rglob("captions.json"))


def test_second_pass_fixes_a_misheard_term_and_logs_it(fakes, tmp_path):
    out, ctx = transcribe(tmp_path)
    auto = " ".join(c.text for c in out[1].chunks)
    assert "dykstra" not in auto and "today dijkstra on graphs" in auto
    log = json.loads((tmp_path / "term_corrections.json").read_text())
    assert log == [{"video_id": "autocap0002", "time": 5.9, "from": "dykstra", "to": "dijkstra"}]
    assert any("dykstra -> dijkstra" in line for line in ctx.log)
    assert "Dijkstra's algorithm" in out[0].chunks[0].text      # possessive left alone


def chunked(*texts):
    return [Transcript(video_id=f"v{i}", source="asr",
                       chunks=[TranscriptChunk(start=0, end=1, text=t)]) for i, t in enumerate(texts)]


def test_inflections_and_protected_words_are_not_fixed():
    ts = chunked("recursion " * 6 + "recursive recursions", "pointer " * 6 + "painter")
    fixes = find_corrections(ts)
    assert "recursive" not in fixes and "recursions" not in fixes
    assert not find_corrections(chunked("sorting " * 6 + "sorted", "binary " * 6 + "binaries"))
    assert fixes == {"painter": "pointer"}
    assert find_corrections(ts, protected=("painter",)) == {}


def test_corrections_keep_the_original_case():
    ts = chunked("Kruskal kruskal kruskal kruskal and Kruskol")
    fixed, log = apply_corrections(ts, find_corrections(ts))
    assert fixed[0].chunks[0].text.endswith("and Kruskal") and len(log) == 1


@pytest.mark.parametrize("a,b,d", [("dykstra", "dijkstra", 2), ("heap", "heap", 0),
                                   ("queue", "queues", 1), ("kruskol", "kruskal", 1)])
def test_edit_distance(a, b, d):
    assert edit_distance(a, b) == d


def test_edit_distance_gives_up_past_the_limit():
    assert edit_distance("abc", "xyzxyz", limit=3) > 3
    assert edit_distance("ab", "abcdefgh", limit=2) > 2


def test_clean_drops_music_notes_and_tags():
    assert whisper.clean("♪ We're no strangers ♪ [Applause]") == "We're no strangers"


def test_log_lines_survive_a_narrow_console(monkeypatch, tmp_path):
    import io
    import sys
    narrow = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", narrow)
    PipelineContext(run_dir=tmp_path).info("title with ♪ in it")
    narrow.flush()
    assert b"title with ? in it" in narrow.buffer.getvalue()


@pytest.mark.parametrize("rare,frequent", [("structural", "structure"), ("independence", "independent"),
                                           ("dependency", "dependence"), ("distance", "distant")])
def test_word_forms_seen_in_a_real_playlist_are_not_fixed(rare, frequent):
    # the Copula Short Course run corrected structural -> structure, independence -> independent
    assert find_corrections(chunked(f"{frequent} " * 8 + rare)) == {}


def test_a_real_misspelling_from_that_run_is_still_fixed():
    assert find_corrections(chunked("clayton " * 8 + "clayon")) == {"clayon": "clayton"}
