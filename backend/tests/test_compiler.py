from pathlib import Path
from contracts import EdgeStatus, Role, load_artifact
from modules.compiler import compile_playlist, run_single_stage
from modules.compiler.stage import REGISTRY, get_stage


def test_every_plug_registers_with_a_name_and_contract():
    get_stage("edges.evidence")
    assert "transcribe.captions_then_whisper" in REGISTRY
    for cls in REGISTRY.values():
        assert "." in cls.name and isinstance(cls.needs, tuple)


def test_pipeline_finds_taught_and_hidden_concepts(tiny_graph):
    ids = {c.id: c for c in tiny_graph.concepts}
    assert ids["linked_list"].taught and ids["array"].taught and ids["stack"].taught
    assert not ids["pointer"].taught            # used but never taught: hidden prerequisite


def test_evidence_edges(tiny_graph):
    pairs = {(e.prereq, e.target) for e in tiny_graph.edges}
    assert ("pointer", "linked_list") in pairs   # the segment teaching linked lists uses pointer
    assert ("linked_list", "stack") in pairs
    assert all(e.status in (EdgeStatus.soft, EdgeStatus.enforced) for e in tiny_graph.edges)


def test_every_stage_saves_its_artifact(tmp_path):
    compile_playlist("configs/pipeline.dev.yaml", "fixtures/playlists/tiny_ds.json", tmp_path)
    names = sorted(p.name for p in tmp_path.glob("*.json") if p.name[0].isdigit())
    assert names[0] == "01_videos.json" and names[-1] == "08_graph.json"


def test_rerun_one_stage_from_saved_artifacts(tmp_path):
    compile_playlist("configs/pipeline.dev.yaml", "fixtures/playlists/tiny_ds.json", tmp_path)
    edges = run_single_stage("edges", tmp_path)
    assert edges == load_artifact("edges", tmp_path / "07_edges.json")


def test_roles_include_forward_and_review(tiny_graph, tmp_path):
    compile_playlist("configs/pipeline.dev.yaml", "fixtures/playlists/tiny_ds.json", tmp_path)
    mentions = load_artifact("mentions", tmp_path / "05_mentions.json")
    roles = {m.role for m in mentions}
    assert {Role.teach, Role.use, Role.review, Role.forward} <= roles


def test_evidence_edges_reach_every_concept_a_segment_teaches(tmp_path):
    from contracts import Concept, Mention
    from modules.compiler.stage import PipelineContext
    concepts = [Concept(id="linked_list", name="linked list", taught=True, teaching_segment_id="v2-s2"),
                Concept(id="node", name="node", taught=True, teaching_segment_id="v2-s2"),
                Concept(id="pointer", name="pointer", taught=False)]
    mentions = [Mention(id="m1", segment_id="v2-s2", concept_name="pointer", quote="a pointer",
                        time=0, role=Role.use)]
    edges = get_stage("edges.evidence").run(PipelineContext(run_dir=tmp_path), mentions=mentions,
                                            concepts=concepts)
    assert {(e.prereq, e.target) for e in edges} == {("pointer", "linked_list"), ("pointer", "node")}


def test_on_stage_reports_start_logs_and_end_of_every_stage(tmp_path):
    events = []
    compile_playlist("configs/pipeline.dev.yaml", "fixtures/playlists/tiny_ds.json", tmp_path,
                     on_stage=events.append)
    by_stage = {}
    for e in events:
        by_stage.setdefault(e["index"], []).append(e)
    assert sorted(by_stage) == list(range(1, 9)) and events[-1]["total"] == 8
    for evs in by_stage.values():
        assert evs[0]["status"] == "running" and evs[-1]["status"] == "done"
    merge = by_stage[6]
    assert any("concepts" in line for e in merge[1:-1] for line in e["log"])   # live log lines
    assert events[-1]["name"] == "calibrate.basic" and events[-1]["seconds"] >= 0


def test_progress_reaches_the_listener(tmp_path):
    from modules.compiler.stage import PipelineContext
    seen = []
    ctx = PipelineContext(run_dir=tmp_path, listener=lambda kind, payload: seen.append((kind, payload)))
    ctx.progress(3, 12, "video")
    ctx.info("hello")
    assert seen == [("progress", (3, 12, "video")), ("log", "hello")]


def test_on_stage_reports_a_failure(tmp_path, monkeypatch):
    from modules.compiler.stages.edges import evidence
    def boom(self, ctx, **kw):
        raise ValueError("bad edge")
    monkeypatch.setattr(evidence.EvidenceEdges, "run", boom)
    events = []
    import pytest
    with pytest.raises(ValueError):
        compile_playlist("configs/pipeline.dev.yaml", "fixtures/playlists/tiny_ds.json", tmp_path,
                         on_stage=events.append)
    assert events[-1]["name"] == "edges.evidence" and events[-1]["status"] == "failed"


def test_a_new_compile_clears_files_left_by_an_earlier_one(tmp_path):
    (tmp_path / "09_stale.json").write_text("{}")         # e.g. from a longer pipeline
    compile_playlist("configs/pipeline.dev.yaml", "fixtures/playlists/tiny_ds.json", tmp_path)
    names = sorted(p.name for p in tmp_path.glob("[0-9][0-9]_*.json"))
    assert "09_stale.json" not in names and names[-1] == "08_graph.json"
