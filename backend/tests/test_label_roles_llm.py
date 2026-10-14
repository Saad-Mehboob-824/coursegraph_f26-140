import json
from pathlib import Path
import pytest
import yaml
from contracts import Mention, Role, Segment, load_artifact
from modules.compiler import compile_playlist
from modules.compiler.stage import PipelineContext, get_stage
from modules.compiler.stages.label_roles import llm as roles_plug

REPLIES = json.loads(Path("fixtures/llm/label_roles_tiny_ds.json").read_text())


@pytest.fixture(scope="module")
def dev_run(tmp_path_factory):
    run = tmp_path_factory.mktemp("dev")
    compile_playlist("configs/pipeline.dev.yaml", "fixtures/playlists/tiny_ds.json", run)
    unlabelled = [m.model_copy(update={"role": None})
                  for m in load_artifact("mentions", run / "04_mentions.json")]
    return load_artifact("segments", run / "03_segments.json"), unlabelled


def replies_for(segments):
    def answer(prompt):
        shown = prompt.split("\nSegment:\n", 1)[1]                  # not the worked example
        seg = next(s for s in segments if s.text in shown)
        return REPLIES[seg.id][1 if "previous reply was not valid" in prompt else 0]
    return answer


def label(mentions, segments, tmp_path, **params):
    """LLM only: these tests check the LLM path; the cue-rule tests are further down."""
    ctx = PipelineContext(run_dir=tmp_path, params={"backend": "scripted", "cue_rules": False, **params})
    return get_stage("label_roles.llm").run(ctx, mentions=mentions, segments=segments), ctx


def test_every_role_comes_back_and_case_does_not_matter(scripted_llm, dev_run, tmp_path):
    segments, mentions = dev_run
    scripted_llm(replies_for(segments))
    out, _ = label(mentions, segments, tmp_path)
    role = {m.id: m.role for m in out}
    assert role["m1"] == Role.teach and role["m4"] == Role.forward and role["m5"] == Role.forward
    assert role["m8"] == Role.teach and role["m11"] == Role.teach and role["m15"] == Role.use
    assert {Role.teach, Role.use, Role.review, Role.forward} <= set(role.values())


def test_same_mentions_in_the_same_order(scripted_llm, dev_run, tmp_path):
    segments, mentions = dev_run
    scripted_llm(replies_for(segments))
    out, _ = label(mentions, segments, tmp_path)
    assert [m.model_copy(update={"role": None}) for m in out] == mentions


def test_invalid_role_is_retried(scripted_llm, dev_run, tmp_path):
    segments, mentions = dev_run
    backend = scripted_llm(replies_for(segments))
    out, ctx = label(mentions, segments, tmp_path)
    assert next(m for m in out if m.id == "m9").role == Role.review
    retry = next(p for p in backend.prompts if "previous reply was not valid" in p)
    assert "labels.0.role" in retry and "recap" not in retry.split("not valid")[1][:20]


def test_missing_labels_and_skipped_segments_are_logged(scripted_llm, dev_run, tmp_path):
    segments, mentions = dev_run
    scripted_llm(replies_for(segments))
    out, ctx = label(mentions, segments, tmp_path)
    role = {m.id: m.role for m in out}
    assert role["m14"] is None and any("no role given for ['m14']" in l for l in ctx.log)
    assert role["m23"] is None and role["m24"] is None
    assert any(l.startswith("WARNING roles v3-s2") for l in ctx.log)
    assert role["m18"] == Role.teach                       # out-of-range number 9 ignored


def test_one_call_per_segment_with_its_text_and_mentions(scripted_llm, dev_run, tmp_path):
    segments, mentions = dev_run
    backend = scripted_llm(replies_for(segments))
    label(mentions, segments, tmp_path)
    assert len(backend.prompts) == len(segments) + 2       # a retry each for v2-s1, v3-s2
    v2s2 = next(p for p in backend.prompts if "A linked list is a chain of nodes" in p.split("\nSegment:\n")[1])
    assert '5. node: "holds a value and a pointer to the next node."' in v2s2
    assert v2s2.startswith(roles_plug.PROMPT.read_text(encoding="utf-8")[:50])


def test_big_segment_is_labelled_in_batches(scripted_llm, tmp_path):
    seg = Segment(id="v1-s1", video_id="v1", start=0, end=60, text="A heap is a tree.")
    ms = [Mention(id=f"m{i}", segment_id="v1-s1", concept_name="heap", quote=f"A heap ({i})", time=0)
          for i in range(1, 8)]
    backend = scripted_llm(lambda p: '{"labels": [' + ", ".join(
        f'{{"n": {i}, "role": "use"}}' for i in range(1, 4)) + "]}")
    out, _ = label(ms, [seg], tmp_path, batch=3)
    assert len(backend.prompts) == 3 and [m.role for m in out].count(Role.use) == 7


def test_plug_swaps_into_the_dev_pipeline(scripted_llm, dev_run, tmp_path):
    segments, _ = dev_run
    scripted_llm(replies_for(segments))
    config = yaml.safe_load(Path("configs/pipeline.dev.yaml").read_text())
    config["stages"][4] = {"label_roles.llm": {"backend": "scripted", "cue_rules": False}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(config))
    graph = compile_playlist(tmp_path / "c.yaml", "fixtures/playlists/tiny_ds.json", tmp_path / "run")
    pairs = {(e.prereq, e.target) for e in graph.edges}
    assert ("pointer", "linked_list") in pairs and ("linked_list", "stack") in pairs
    assert not {c.id: c for c in graph.concepts}["pointer"].taught


def test_prompt_shows_no_role_placeholder_a_small_model_could_copy():
    # Qwen 1.5B copied '"role": "teach, use, review or forward"' verbatim from an earlier prompt
    import re
    text = roles_plug.PROMPT.read_text(encoding="utf-8")
    for role in re.findall(r'"role": "([^"]*)"', text):
        assert role in ("teach", "use", "review", "forward"), role


def everything_is_use(prompt):
    return '{"labels": [' + ", ".join(f'{{"n": {i}, "role": "use"}}' for i in range(1, 40)) + "]}"


def cue_run(dev_run, tmp_path, scripted_llm):
    segments, mentions = dev_run
    backend = scripted_llm(everything_is_use)
    ctx = PipelineContext(run_dir=tmp_path, params={"backend": "scripted"})
    out = get_stage("label_roles.llm").run(ctx, mentions=mentions, segments=segments)
    return {m.id: m for m in out}, ctx.log, backend


def test_fixture_forward_and_review_sentences_go_by_cue_words(scripted_llm, dev_run, tmp_path):
    out, log, _ = cue_run(dev_run, tmp_path, scripted_llm)
    # "Later we will see recursion on arrays."  "Next week we look at linked lists."
    assert out["m5"].role == Role.forward and out["m4"].role == Role.forward
    assert out["m7"].role == Role.forward
    # "Last time we saw that an array stores elements next to each other."
    assert out["m9"].role == Role.review
    assert any("m5" in l and "forward by cue 'later'" in l for l in log)
    assert any("m7" in l and "forward by cue 'next week'" in l for l in log)
    assert any("m9" in l and "review by cue 'last time'" in l for l in log)


def test_cue_in_the_next_sentence_does_not_leak_into_a_mention(scripted_llm, dev_run, tmp_path):
    # m2 pointer's quote runs on into "... Later we w", but its sentence has no cue
    out, log, _ = cue_run(dev_run, tmp_path, scripted_llm)
    assert "Later" in out["m2"].quote and out["m2"].role == Role.use
    assert any("m2" in l and "use by llm" in l for l in log)


def test_cued_mentions_are_not_sent_to_the_llm(scripted_llm, dev_run, tmp_path):
    _, _, backend = cue_run(dev_run, tmp_path, scripted_llm)
    listed = "".join(p.split("\nMentions:\n", 1)[1] for p in backend.prompts)
    assert "recursion" not in listed                 # m5 was settled by its cue
    assert not any("Last time we saw" in p.split("\nSegment:\n", 1)[1] for p in backend.prompts)


def test_role_paths_are_saved_with_the_run(scripted_llm, dev_run, tmp_path):
    import json
    cue_run(dev_run, tmp_path, scripted_llm)
    paths = json.loads((tmp_path / "role_paths.json").read_text())
    assert paths["m9"] == "cue 'last time'" and paths["m1"] == "llm"
