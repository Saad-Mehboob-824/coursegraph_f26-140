import json
import re
from pathlib import Path
import pytest
import yaml
from contracts import Segment, load_artifact
from modules.compiler import compile_playlist
from modules.compiler.stage import PipelineContext, get_stage
from modules.compiler.stages.extract import llm as extract

REPLIES = json.loads(Path("fixtures/llm/extract_tiny_ds.json").read_text())


@pytest.fixture(scope="module")
def segments(tmp_path_factory):
    run = tmp_path_factory.mktemp("dev")
    compile_playlist("configs/pipeline.dev.yaml", "fixtures/playlists/tiny_ds.json", run)
    return load_artifact("segments", run / "03_segments.json")


def replies_for(segments):
    """Answer each prompt with the saved reply for the segment it shows; the second
    saved reply answers the retry."""
    def answer(prompt):
        transcript = prompt.rsplit("Transcript:\n", 1)[1]        # not the worked example
        shown = re.sub(r"\[[\d.]+\] ", "", transcript).replace("\n", " ")
        seg = next(s for s in segments if s.text[:30] in shown)
        attempts = REPLIES[seg.id]
        return attempts[1 if "previous reply was not valid" in prompt else 0]
    return answer


def run_extract(segments, tmp_path, **params):
    ctx = PipelineContext(run_dir=tmp_path, params={"backend": "scripted", **params})
    return get_stage("extract.llm").run(ctx, segments=segments), ctx


def test_mentions_keep_transcript_words_and_times(scripted_llm, segments, tmp_path):
    scripted_llm(replies_for(segments))
    out, _ = run_extract(segments, tmp_path)
    by_seg = {s.id: s for s in segments}
    for m in out:
        seg = by_seg[m.segment_id]
        assert m.quote in seg.text and seg.start <= m.time <= seg.end
    assert len({m.id for m in out}) == len(out)
    first = out[0]
    assert (first.concept_name, first.quote, first.time) == ("array", "An array is a block of memory", 0.0)


def test_misquote_is_matched_to_the_real_words(scripted_llm, segments, tmp_path):
    scripted_llm(replies_for(segments))
    out, _ = run_extract(segments, tmp_path)
    ll = next(m for m in out if m.segment_id == "v2-s2" and m.concept_name == "linked list")
    assert ll.quote == "A linked list is a chain of nodes where each node holds a value"


def test_hallucinated_or_unrelated_quotes_are_dropped_and_logged(scripted_llm, segments, tmp_path):
    scripted_llm(replies_for(segments))
    out, ctx = run_extract(segments, tmp_path)
    names = {(m.segment_id, m.concept_name) for m in out}
    assert ("v1-s2", "hash table") not in names and ("v2-s2", "memory") not in names
    assert ("v2-s3", "thing") not in names                      # vague words never count
    assert sum(": dropped '" in line for line in ctx.log) == 2


def test_retry_once_then_skip_with_a_warning(scripted_llm, segments, tmp_path):
    backend = scripted_llm(replies_for(segments))
    out, ctx = run_extract(segments, tmp_path)
    assert ("v1-s3", "linked list") in {(m.segment_id, m.concept_name) for m in out}
    assert not [m for m in out if m.segment_id == "v3-s1"]
    assert any(line.startswith("WARNING extract v3-s1") for line in ctx.log)
    assert len(backend.prompts) == len(segments) + 2              # two retries


def test_prompt_comes_from_prompt_txt_with_timestamped_lines(scripted_llm, segments, tmp_path):
    backend = scripted_llm(replies_for(segments))
    run_extract(segments[:2], tmp_path)
    assert backend.prompts[0].startswith(extract.PROMPT.read_text(encoding="utf-8")[:60])
    assert "[180.0] We access an array element" in backend.prompts[1]
    assert "[420.0]" not in backend.prompts[1] and "Later we will see" in backend.prompts[1]


def test_rerun_hits_the_reply_cache(scripted_llm, segments, tmp_path):
    backend = scripted_llm(replies_for(segments))
    first, _ = run_extract(segments, tmp_path, cache=True)
    n = len(backend.prompts)
    again, _ = run_extract(segments, tmp_path, cache=True)
    assert again == first and len(backend.prompts) == n


def test_long_segment_is_sent_in_parts(scripted_llm, tmp_path):
    text = " ".join(f"Sentence {i} is about the heap." for i in range(300))     # 1800 words
    seg = Segment(id="v9-s1", video_id="v9", start=0, end=900, text=text)
    backend = scripted_llm(lambda p: '{"mentions": [{"concept": "heap", "quote": "Sentence 7 is about the heap", "time": 0}]}')
    out, _ = run_extract([seg], tmp_path, max_words=400)
    assert len(backend.prompts) == 5 and all(len(p.split()) < 900 for p in backend.prompts)
    assert len(out) == 1                                            # same place, kept once


def test_plug_swaps_into_the_dev_pipeline(scripted_llm, segments, tmp_path):
    scripted_llm(replies_for(segments))
    config = yaml.safe_load(Path("configs/pipeline.dev.yaml").read_text())
    config["stages"][3] = {"extract.llm": {"backend": "scripted"}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(config))
    graph = compile_playlist(tmp_path / "c.yaml", "fixtures/playlists/tiny_ds.json", tmp_path / "run")
    ids = {c.id for c in graph.concepts}
    assert {"array", "linked_list", "pointer", "node", "stack"} <= ids
    assert ("pointer", "linked_list") in {(e.prereq, e.target) for e in graph.edges}


@pytest.mark.parametrize("quote,found", [
    ("An array is a block of memory", "An array is a block of memory"),
    ("an ARRAY is a block of memory,", "An array is a block of memory"),
    ("A hash table maps keys", None),
])
def test_locate(quote, found):
    text = "An array is a block of memory that stores elements next to each other."
    span = extract.locate(quote, text)
    assert (text[span[0]:span[1]] if span else None) == found
