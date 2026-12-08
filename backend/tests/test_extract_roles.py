"""extract.llm with a scripted LLM, and the role rules."""
import json
import pytest
from contracts import Chunk, Line, Mention, Role, Segment, SegmentKind
from modules.compiler.stage import PipelineContext, get_stage
from modules.compiler.stages.extract import llm as extract


def chunk(lines, seg="v1-s1", idx=1, overlap=0):
    ls = [Line(n=i + 1, start=10 * i, end=10 * i + 9, text=t) for i, t in enumerate(lines)]
    return Chunk(id=f"{seg}-c{idx}", segment_id=seg, video_id="v1", index=idx, start=ls[0].start,
                 end=ls[-1].end, lines=ls, overlap_lines=overlap)


C1 = chunk(["A linked list is a chain of nodes where each node holds a value.",
            "We access the next node through a pointer stored in the node.",
            "Next week we look at stacks."])


def concept(**kw):
    base = {"name": "linked list", "canonical": "linked list", "kind": "data_structure", "role": "teach",
            "importance": 3, "quote": "A linked list is a chain of nodes", "line": 1,
            "definition": "A chain of nodes."}
    return {**base, **kw}


def run(scripted_llm, answer, chunks, **params):
    scripted_llm(answer)
    ctx = PipelineContext(run_dir=params.pop("run_dir"), params={"backend": "scripted", "cache": False, **params})
    return get_stage("extract.llm").run(ctx, chunks=chunks), ctx


def test_valid_reply_becomes_mentions_with_exact_times(scripted_llm, tmp_path):
    reply = json.dumps({"concepts": [concept(), concept(name="pointer", canonical="pointer", role="use", importance=2,
                                                       quote="through a pointer stored in the node", line=2, definition="")]})
    out, ctx = run(scripted_llm, lambda p: reply, [C1], run_dir=tmp_path)
    assert [m.canonical for m in out] == ["linked list", "pointer"]
    ll, ptr = out
    assert ll.role == Role.teach and ll.definition == "A chain of nodes." and ll.line == 1 and ll.time == 0.0
    assert ptr.role == Role.use and ptr.definition == "" and ptr.line == 2 and 10 <= ptr.time < 19
    assert ptr.quote == "through a pointer stored in the node" and ptr.confidence == 1.0
    assert ptr.chunk_id == "v1-s1-c1" and ptr.importance == 2 and ptr.kind.value == "data_structure"
    assert (tmp_path / "00_extract.attempts.json").exists() and (tmp_path / "00_extract.rejected.json").exists()


def test_prompt_has_task_markers_and_timestamped_lines(scripted_llm, tmp_path):
    backend = scripted_llm(lambda p: '{"concepts": []}')
    get_stage("extract.llm").run(PipelineContext(run_dir=tmp_path, params={"backend": "scripted", "cache": False}),
                                 chunks=[C1])
    p = backend.prompts[0]
    assert p.startswith("TASK: extract\nVIDEO: v1\nCHUNK: v1-s1-c1")
    assert "[L1 0:00] A linked list" in p and "[L3 0:20] Next week" in p


@pytest.mark.parametrize("bad,reason", [
    (concept(name="hash table", canonical="hash table", quote="a hash table maps keys to values"), "quote not in the transcript"),
    (concept(name="stack", canonical="stack", quote="A linked list is a chain of nodes"), "quote does not mention the concept"),
    (concept(name="thing", canonical="thing"), "vague or empty name"),
    (concept(name="ptr1", canonical="ptr1", quote="A linked list is a chain of nodes"), "looks like a variable name, not a concept"),
    (concept(line=9), "line 9 is not in the chunk"),
])
def test_bad_concepts_are_rejected_with_a_reason(scripted_llm, tmp_path, bad, reason):
    out, ctx = run(scripted_llm, lambda p: json.dumps({"concepts": [bad]}), [C1], run_dir=tmp_path)
    assert out == []
    rejected = json.loads((tmp_path / "00_extract.rejected.json").read_text(encoding="utf-8"))
    assert rejected[0]["reason"] == reason


def test_invalid_replies_are_retried_then_the_chunk_is_skipped(scripted_llm, tmp_path):
    answers = iter(['{"concepts": [{"name": "x"}]}', "nonsense", json.dumps({"concepts": [concept()]})])
    out, ctx = run(scripted_llm, lambda p: next(answers), [C1], run_dir=tmp_path, retries=2)
    assert len(out) == 1
    attempts = json.loads((tmp_path / "00_extract.attempts.json").read_text())["v1-s1-c1"]
    assert [a["ok"] for a in attempts] == [False, False, True] and attempts[0]["error"].startswith("concepts.0")
    out2, ctx2 = run(scripted_llm, lambda p: "nonsense", [C1], run_dir=tmp_path, retries=1)
    assert out2 == [] and any("skipped" in line for line in ctx2.log)


def test_case_and_whitespace_in_enums_are_tolerated(scripted_llm, tmp_path):
    reply = json.dumps({"concepts": [concept(role=" Teach ", kind="Data Structure")]})
    out, _ = run(scripted_llm, lambda p: reply, [C1], run_dir=tmp_path)
    assert out[0].role == Role.teach and out[0].kind.value == "data_structure"


def test_quote_across_two_lines_is_placed_on_the_concept_line(scripted_llm, tmp_path):
    reply = json.dumps({"concepts": [concept(name="pointer", canonical="pointer", role="use", importance=1,
                                             quote="holds a value. We access the next node through a pointer", line=1,
                                             definition="")]})
    out, _ = run(scripted_llm, lambda p: reply, [C1], run_dir=tmp_path)
    assert len(out) == 1 and out[0].line == 2 and out[0].confidence < 1.0


def test_overlap_duplicates_are_kept_once(scripted_llm, tmp_path):
    c1 = chunk(["A linked list is a chain of nodes.", "We access the next node through a pointer."], idx=1)
    c2 = chunk(["We access the next node through a pointer.", "Each push on the stack is constant time."],
               idx=2, overlap=1)
    c2.lines[0].start, c2.lines[0].end = 10, 19             # the shared line keeps its time
    c2.lines[1].start, c2.lines[1].end = 20, 29
    ptr = concept(name="pointer", canonical="pointer", role="use", importance=1,
                  quote="We access the next node through a pointer", definition="")

    def answer(p):
        if "CHUNK: v1-s1-c1" in p:
            return json.dumps({"concepts": [{**ptr, "line": 2}]})
        return json.dumps({"concepts": [{**ptr, "line": 1}]})
    out, _ = run(scripted_llm, answer, [c1, c2], run_dir=tmp_path)
    assert len(out) == 1 and out[0].chunk_id == "v1-s1-c1"
    rejected = json.loads((tmp_path / "00_extract.rejected.json").read_text())
    assert "overlap" in rejected[0]["reason"]


def test_locate_helpers():
    from modules.compiler.textmatch import locate, names_concept
    text = "An array is a block of memory that stores elements next to each other."
    assert locate("An array is a block of memory", text)[:2] == (0, 29)
    assert locate("an ARRAY is a block of memory,", text)[2] == 1.0
    assert locate("A hash table maps keys", text) is None
    assert names_concept("recursion", "we will see recursive calls") and not names_concept("heap", "a stack")


# ---- role rules ----

def mention(mid, concept, quote, role, seg="v1-s1", chunk_id="v1-s1-c1", line=1):
    return Mention(id=mid, segment_id=seg, concept_name=concept, quote=quote, time=0, role=role,
                   canonical=concept, chunk_id=chunk_id, line=line, role_source="llm")


def test_rules_fix_review_and_forward_but_not_bare_later(tmp_path):
    c = chunk(["Last time we met the queue.", "Later on we use the queue again.",
               "In the next video we build a heap.", "Recall that a stack is last in first out."])
    segs = [Segment(id="v1-s1", video_id="v1", start=0, end=40, text=c.text)]
    ms = [mention("m1", "queue", "Last time we met the queue", Role.use, line=1),
          mention("m2", "queue", "we use the queue again", Role.use, line=2),
          mention("m3", "heap", "we build a heap", Role.teach, line=3),
          mention("m4", "stack", "a stack is last in first out", Role.teach, line=4)]
    out = get_stage("label_roles.rules").run(PipelineContext(run_dir=tmp_path), mentions=ms, segments=segs, chunks=[c])
    roles = {m.id: (m.role, m.role_source) for m in out}
    assert roles["m1"] == (Role.review, "rule:last time")
    assert roles["m2"] == (Role.use, "llm")
    assert roles["m3"] == (Role.forward, "rule:in the next video")
    assert roles["m4"][0] == Role.review
    changes = json.loads((tmp_path / "00_label_roles.changes.json").read_text())
    assert {ch["mention"] for ch in changes} == {"m1", "m3", "m4"}


def test_recap_segments_demote_teach(tmp_path):
    c = chunk(["Today we recap: a queue is first in first out."])
    segs = [Segment(id="v1-s1", video_id="v1", start=0, end=10, text=c.text, kind=SegmentKind.recap)]
    ms = [mention("m1", "queue", "a queue is first in first out", Role.teach)]
    out = get_stage("label_roles.rules").run(PipelineContext(run_dir=tmp_path), mentions=ms, segments=segs, chunks=[c])
    assert out[0].role == Role.review and out[0].role_source == "segment:recap"


def test_unlabelled_mentions_get_teach_from_a_definition_pattern(tmp_path):
    c = chunk(["A stack is a last in first out structure.", "We push onto the stack."])
    segs = [Segment(id="v1-s1", video_id="v1", start=0, end=20, text=c.text)]
    ms = [mention("m1", "stack", "A stack is a last in first out", None, line=1),
          mention("m2", "stack", "We push onto the stack", None, line=2)]
    out = get_stage("label_roles.rules").run(PipelineContext(run_dir=tmp_path), mentions=ms, segments=segs, chunks=[c])
    assert [m.role for m in out] == [Role.teach, Role.use]
