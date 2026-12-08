"""Whole-pipeline checks: the dev course, the real Neso course through the oracle, the run
folder contract, reruns, configs and the API."""
import json
import os
from pathlib import Path
import pytest
import yaml
from contracts import EdgeStatus, Role, load_artifact
from modules.compiler import compile_playlist, load_run, pipeline_stages, required_models, run_single_stage
from modules.compiler.stage import REGISTRY, get_stage
from tests.conftest import DEV, FIXTURE, NESO, TINY


def test_every_plug_registers_with_a_name_and_contract():
    get_stage("edges.evidence")
    for cls in REGISTRY.values():
        assert "." in cls.name and isinstance(cls.needs, tuple) and not getattr(cls, "todo", False)
    assert {"chunk.lines", "merge.canonical", "layout.layered", "report.summary"} <= set(REGISTRY)


def test_dev_course_finds_taught_and_hidden_concepts(tiny_run):
    g = tiny_run["graph"]
    ids = {c.id: c for c in g.concepts}
    assert ids["linked_list"].taught and ids["array"].taught and ids["stack"].taught
    assert not ids["pointer"].taught                                     # used but never taught
    pairs = {(e.prereq, e.target) for e in g.edges}
    # linked list -> node -> stack: the direct linked list -> stack edge is implied and pruned
    assert ("pointer", "linked_list") in pairs and ("linked_list", "node") in pairs and ("node", "stack") in pairs
    assert ("linked_list", "stack") not in pairs
    assert all(e.status in (EdgeStatus.soft, EdgeStatus.enforced) for e in g.edges)
    assert {m.role for m in tiny_run["mentions"]} >= {Role.teach, Role.use, Role.review, Role.forward}
    assert tiny_run["layout"].groups and tiny_run["report"]["summary"]["concepts"] == len(g.concepts)


def test_run_folder_holds_every_artifact_side_artifact_and_manifest(tmp_path):
    compile_playlist(DEV, TINY, tmp_path)
    names = sorted(p.name for p in tmp_path.glob("[0-9][0-9]_*.json"))
    assert names[0] == "01_videos.json" and "09_graph.json" in names and names[-1] == "11_report.json"
    assert "07_merge.dropped.json" in names and "08_edges.pruned.json" in names
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert [st["name"] for st in manifest["stages"]] == pipeline_stages(DEV)
    assert all(st["status"] == "done" and "seconds" in st for st in manifest["stages"])
    assert (tmp_path / "timings.json").exists() and (tmp_path / "config.yaml").exists()
    loaded = load_run(tmp_path)
    assert set(loaded) >= {"videos", "transcripts", "segments", "chunks", "mentions", "concepts", "edges", "graph", "layout", "report"}


def test_rerun_one_stage_from_saved_artifacts(tmp_path):
    compile_playlist(DEV, TINY, tmp_path)
    edges = run_single_stage("edges", tmp_path)
    assert edges == load_artifact("edges", tmp_path / "08_edges.json")
    layout = run_single_stage("layout.layered", tmp_path)
    assert layout == load_artifact("layout", tmp_path / "10_layout.json")


def test_a_failing_stage_is_recorded_in_the_manifest(tmp_path, monkeypatch):
    from modules.compiler.stages.edges import evidence

    def boom(self, ctx, **kw):
        raise ValueError("bad edge")
    monkeypatch.setattr(evidence.EvidenceEdges, "run", boom)
    events = []
    with pytest.raises(ValueError):
        compile_playlist(DEV, TINY, tmp_path, on_stage=events.append)
    assert events[-1]["name"] == "edges.evidence" and events[-1]["status"] == "failed"
    failed = json.loads((tmp_path / "manifest.json").read_text())["stages"][-1]
    assert failed["status"] == "failed" and failed["error"] == "bad edge"


def test_overrides_swap_a_backend(tmp_path, scripted_llm):
    scripted_llm(lambda p: '{"concepts": []}')
    arts = __import__("modules.compiler", fromlist=["compile_run"]).compile_run(
        FIXTURE, NESO, tmp_path, overrides={"extract.llm": {"backend": "scripted"}, "ingest.fixture": {"max_videos": 1}})
    assert arts["mentions"] == [] and arts["graph"].concepts == []


# ---- the real course, offline ----

def test_neso_graph_is_clean(neso_run):
    g, report = neso_run["graph"], neso_run["report"]["summary"]
    v1 = json.loads(Path("fixtures/courses/neso_linked_list/v1_stats.json").read_text())
    assert report["mentioned_once_pct"] == 0 and v1["mentioned_once_pct"] >= 40
    assert report["hidden_pct"] <= 15 < v1["hidden_pct"]
    assert report["isolated_pct"] <= 20 < v1["isolated_pct"]
    assert report["max_degree"] <= 10 < v1["max_degree"]
    assert report["duplicate_name_groups"] == [] and report["cycles_cut"] == 0
    assert len(report["probability_histogram"]) >= 4                    # graded, not flat
    assert 25 <= len(g.concepts) <= 50 and g.stats["enforced"] >= 5


def test_neso_edges_point_forward_and_are_backed_by_evidence(neso_run):
    g, mentions = neso_run["graph"], {m.id: m for m in neso_run["mentions"]}
    by = {c.id: c for c in g.concepts}
    segs = {s.id for s in g.segments}
    for e in g.edges:
        a, b = by[e.prereq], by[e.target]
        if a.taught and b.taught:
            assert (a.unit, a.taught_at) < (b.unit, b.taught_at), (e.prereq, e.target)
        assert e.evidence_mention_id in mentions and e.reason
        assert e.support >= 1 and 0.55 <= e.probability <= 0.95
    for c in g.concepts:
        assert c.mention_count >= 2 or c.importance == 3
        if c.taught:
            assert c.teaching_segment_id in segs and c.unit >= 1 and c.taught_at is not None
            assert g.segment(c.teaching_segment_id).start - 1 <= c.taught_at <= g.segment(c.teaching_segment_id).end + 1
        else:
            assert c.teaching_segment_id is None and c.unit == 0


def test_neso_merges_spellings_and_keeps_specialisations(neso_run):
    by = {c.id: c for c in neso_run["graph"].concepts}
    assert "linked_list" in by and "singly_linked_list" in by
    assert "exponents" not in by and by["exponent"].mention_count > 40
    assert not any(c.id in ("ptr1", "ptr2", "head1") for c in neso_run["graph"].concepts)


def test_neso_layout_and_chapters_follow_the_playlist(neso_run):
    layout, g = neso_run["layout"], neso_run["graph"]
    assert [grp.id for grp in layout.groups] == [0] + [v.position + 1 for v in sorted(g.videos, key=lambda v: v.position)]
    assert all(len(v.node_ids) <= 40 for v in layout.views)
    nodes = {n.id for n in layout.nodes}
    assert nodes == {c.id for c in g.concepts}
    titled = [s for s in g.segments if s.title]
    assert len(titled) >= 20


def test_neso_run_is_deterministic(neso_run, neso_dir, tmp_path):
    from modules.compiler import compile_run
    again = compile_run(FIXTURE, NESO, tmp_path)
    assert again["graph"].model_dump() == neso_run["graph"].model_dump()
    assert again["layout"].model_dump() == neso_run["layout"].model_dump()


def test_neso_side_artifacts_trace_every_decision(neso_dir):
    names = {p.name for p in Path(neso_dir).glob("*.json")}
    for side in ("03_segment.cuts.json", "04_chunk.stats.json", "05_extract.attempts.json", "05_extract.rejected.json",
                 "06_label_roles.changes.json", "07_merge.groups.json", "07_merge.dropped.json", "07_merge.joins.json",
                 "08_edges.candidates.json", "08_edges.pruned.json", "08_edges.skipped.json", "09_calibrate.cycles.json"):
        assert side in names, side
    report = json.loads((Path(neso_dir) / "11_report.json").read_text())
    assert report["side_artifacts"]["edges.evidence"] == ["08_edges.candidates.json", "08_edges.skipped.json", "08_edges.pruned.json"]


# ---- configs ----

@pytest.mark.parametrize("config", sorted(Path("configs").glob("*.yaml")))
def test_every_config_names_real_plugs(config):
    get_stage("edges.evidence")
    for name in pipeline_stages(config):
        assert name in REGISTRY, f"{config}: {name}"
    assert pipeline_stages(config)[-1] == "report.summary"


def test_remote_config_keeps_v1_models_and_records_replies():
    specs = required_models("configs/pipeline.remote.yaml")
    kinds = {(s.kind, s.name) for s in specs}
    assert ("whisper", "small") in kinds and ("sentence", "all-MiniLM-L6-v2") in kinds and ("remote", "qwen3-8b") in kinds
    cfg = yaml.safe_load(Path("configs/pipeline.remote.yaml").read_text())
    extract = next(st["extract.llm"] for st in cfg["stages"] if isinstance(st, dict) and "extract.llm" in st)
    assert extract["backend"] == "remote" and extract["record"] is True


def test_fixture_config_needs_no_model():
    assert required_models(FIXTURE) == [] and required_models(DEV) == []


# ---- API ----

def test_api_serves_a_run_as_a_course_bundle(neso_dir, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("RUNS_DIR", str(Path(neso_dir).parent))
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    from modules.platform.api import main as api
    client = TestClient(api.app)
    runs = client.get("/runs").json()
    name = Path(neso_dir).name
    assert any(r["name"] == name and r["has_layout"] for r in runs)
    bundle = client.get(f"/runs/{name}").json()
    assert bundle["course_id"] == f"run:{name}" and bundle["graph"]["version"] == "0.2"
    assert bundle["layout"]["groups"] and bundle["report"]["summary"]["concepts"] == len(bundle["graph"]["concepts"])
    chapters = bundle["chapters"]
    assert len(chapters) == 8 and chapters[0]["video"]["position"] == 0
    seg = next(s for ch in chapters for s in ch["segments"] if s["concepts"])
    assert seg["concepts"][0]["id"] in {c["id"] for c in bundle["graph"]["concepts"]}
    assert client.get("/runs/nope").status_code == 404 and client.get("/runs/..").status_code in (400, 404)
    assert client.get("/health").json()["ok"] is True
