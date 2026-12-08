"""merge.canonical, edges.evidence, calibrate.basic and layout.layered on small hand-made inputs."""
import json
from contracts import Concept, ConceptKind, CourseGraph, Edge, EdgeKind, EdgeStatus, Mention, Role, Segment, Video
from modules.compiler.stage import PipelineContext, get_stage

VIDEOS = [Video(id="v1", title="One", position=0), Video(id="v2", title="Two", position=1),
          Video(id="v3", title="Three", position=2)]
SEGS = [Segment(id="v1-s1", video_id="v1", start=0, end=100, text="a"), Segment(id="v1-s2", video_id="v1", start=100, end=200, text="b"),
        Segment(id="v2-s1", video_id="v2", start=0, end=100, text="c"), Segment(id="v3-s1", video_id="v3", start=0, end=100, text="d")]


def m(mid, seg, name, role, time=0.0, importance=1, canonical=None, definition=""):
    return Mention(id=mid, segment_id=seg, concept_name=name, quote=f"... {name} ...", time=time, role=role,
                   canonical=canonical if canonical is not None else name, importance=importance,
                   definition=definition, kind=ConceptKind.data_structure)


def run_merge(mentions, tmp_path, **params):
    ctx = PipelineContext(run_dir=tmp_path, params=params)
    return get_stage("merge.canonical").run(ctx, mentions=mentions, segments=SEGS, videos=VIDEOS), ctx


def test_spellings_merge_into_aliases_and_specialisations_stay_apart(tmp_path):
    ms = [m("m1", "v1-s1", "Linked Lists", Role.teach, 5, 3), m("m2", "v1-s2", "linked list", Role.use, 150),
          m("m3", "v2-s1", "linked-list", Role.use, 10), m("m4", "v2-s1", "singly linked list", Role.teach, 20, 3),
          m("m5", "v3-s1", "singly linked lists", Role.use, 5), m("m6", "v3-s1", "sorting", Role.teach, 10, 2),
          m("m7", "v3-s1", "sort", Role.use, 50)]
    concepts, ctx = run_merge(ms, tmp_path)
    by = {c.id: c for c in concepts}
    assert set(by) == {"linked_list", "singly_linked_list", "sorting"}
    assert by["linked_list"].mention_count == 3 and by["linked_list"].aliases == []
    assert by["singly_linked_list"].mention_count == 2
    assert by["sorting"].aliases == ["sort"] and by["sorting"].mention_count == 2
    groups = json.loads((tmp_path / "00_merge.groups.json").read_text())
    assert "sort" in groups["sorting"]["members"]


def test_support_thresholds_and_dropped_log(tmp_path):
    ms = [m("m1", "v1-s1", "heap", Role.use), m("m2", "v1-s1", "trie", Role.teach, importance=3),
          m("m3", "v1-s1", "graph", Role.use), m("m4", "v2-s1", "graph", Role.use),
          m("m5", "v1-s1", "deque", Role.use), m("m6", "v2-s1", "deque", Role.use), m("m7", "v3-s1", "deque", Role.use)]
    concepts, _ = run_merge(ms, tmp_path, min_mentions=2, min_hidden_mentions=3, keep_single_main_topic=True)
    assert {c.id for c in concepts} == {"trie", "deque"}
    assert {c.id for c in run_merge(ms, tmp_path)[0]} == {"deque"}
    dropped = {d["name"]: d["reason"] for d in json.loads((tmp_path / "00_merge.dropped.json").read_text())}
    assert "below min_mentions" in dropped["heap"] and "never taught" in dropped["graph"]
    concepts, _ = run_merge(ms, tmp_path, min_mentions=2, min_hidden_mentions=3, keep=["heap"])
    assert "heap" in {c.id for c in concepts}


def test_teaching_segment_is_the_strongest_not_the_first(tmp_path):
    ms = [m("m1", "v1-s1", "stack", Role.teach, 10, 1), m("m2", "v2-s1", "stack", Role.teach, 20, 3,
                                                           definition="A last in first out structure."),
          m("m3", "v2-s1", "stack", Role.use, 60), m("m4", "v3-s1", "stack", Role.review, 5)]
    concepts, _ = run_merge(ms, tmp_path, min_mentions=1)
    c = concepts[0]
    assert c.teaching_segment_id == "v2-s1" and c.unit == 2 and c.taught_at == 20 and c.video_id == "v2"
    assert c.definition == "A last in first out structure." and c.teach_count == 2 and c.segment_count == 3


def test_llm_confirms_borderline_pairs(scripted_llm, tmp_path):
    ms = [m("m1", "v1-s1", "binary search tree", Role.teach, 1, 3), m("m2", "v1-s2", "binary sort tree", Role.use, 150),
          m("m3", "v2-s1", "binary sort tree", Role.use, 5)]
    backend = scripted_llm(lambda p: '{"relation": "same", "reason": "two names for one structure"}')
    concepts, _ = run_merge(ms, tmp_path, min_mentions=1, confirm=True, backend="scripted", cache=False)
    assert len(concepts) == 1 and concepts[0].mention_count == 3 and concepts[0].name == "binary search tree"
    confirmed = json.loads((tmp_path / "00_merge.confirmed.json").read_text())
    assert confirmed[0]["relation"] == "same" and len(backend.prompts) == 1


def test_special_cases_are_never_merged_even_if_the_llm_says_same(scripted_llm, tmp_path):
    ms = [m("m1", "v1-s1", "pointer", Role.teach, 1, 3), m("m2", "v1-s2", "null pointer", Role.teach, 150, 3),
          m("m3", "v2-s1", "head pointer", Role.use, 5), m("m4", "v2-s1", "polynomial expression", Role.use, 9),
          m("m5", "v3-s1", "polynomial", Role.teach, 5, 3), m("m6", "v3-s1", "big o notation", Role.teach, 9, 2),
          m("m7", "v3-s1", "big o", Role.use, 50)]
    backend = scripted_llm(lambda p: '{"relation": "same", "reason": "sure"}')
    concepts, _ = run_merge(ms, tmp_path, min_mentions=1, min_hidden_mentions=1, confirm=True, backend="scripted", cache=False)
    by = {c.id: c for c in concepts}
    assert set(by) == {"pointer", "null_pointer", "head_pointer", "polynomial", "big_o_notation"}
    assert by["polynomial"].aliases == ["polynomial expression"] and by["big_o_notation"].aliases == ["big o"]
    assert backend.prompts == []                              # nothing was borderline enough to ask
    apart = json.loads((tmp_path / "00_merge.kept_apart.json").read_text())
    assert {"a": "null pointer", "b": "pointer", "why": "one is a special case of the other"} in apart


# ---- edges ----

def concept(cid, unit, at, seg, taught=True, importance=2, definition=""):
    return Concept(id=cid, name=cid.replace("_", " "), taught=taught, teaching_segment_id=seg if taught else None,
                   unit=unit if taught else 0, taught_at=at if taught else None, importance=importance,
                   video_id=f"v{unit}" if taught else None, definition=definition, mention_count=3)


def run_edges(mentions, concepts, tmp_path, **params):
    ctx = PipelineContext(run_dir=tmp_path, params=params)
    return get_stage("edges.evidence").run(ctx, mentions=mentions, concepts=concepts, segments=SEGS, videos=VIDEOS), ctx


def test_edges_need_a_use_in_the_teaching_segment_of_a_later_concept(tmp_path):
    concepts = [concept("pointer", 1, 10, "v1-s1"), concept("linked_list", 2, 10, "v2-s1"),
                concept("stack", 3, 10, "v3-s1"), concept("heap", 0, None, None, taught=False)]
    ms = [m("m1", "v1-s1", "pointer", Role.teach, 10, 3),
          m("m2", "v2-s1", "pointer", Role.use, 30, 2), m("m3", "v2-s1", "linked list", Role.teach, 10, 3),
          m("m4", "v2-s1", "stack", Role.use, 50),                       # stack taught later: forward reference
          m("m5", "v3-s1", "linked list", Role.review, 5), m("m6", "v3-s1", "stack", Role.teach, 10, 3),
          m("m7", "v3-s1", "heap", Role.use, 20),
          m("m8", "v1-s2", "pointer", Role.use, 150)]                     # not a teaching segment: no edge
    edges, _ = run_edges(ms, concepts, tmp_path)
    pairs = {(e.prereq, e.target): e for e in edges}
    assert set(pairs) == {("pointer", "linked_list"), ("linked_list", "stack"), ("heap", "stack")}
    assert pairs[("pointer", "linked_list")].probability == 0.65 and "+0.10 importance" in pairs[("pointer", "linked_list")].reason
    assert pairs[("linked_list", "stack")].probability == 0.65 and "reviewed" in pairs[("linked_list", "stack")].reason
    assert pairs[("heap", "stack")].kind == EdgeKind.external and pairs[("heap", "stack")].probability == 0.55
    assert pairs[("pointer", "linked_list")].evidence_mention_id == "m2"
    skipped = json.loads((tmp_path / "00_edges.skipped.json").read_text())
    assert any(s["prereq"] == "stack" and "forward" in s["reason"] for s in skipped)


def test_co_taught_concepts_are_not_prerequisites(tmp_path):
    concepts = [concept("coefficient", 1, 10, "v1-s1"), concept("exponent", 1, 12, "v1-s1")]
    ms = [m("m1", "v1-s1", "coefficient", Role.teach, 10, 3), m("m2", "v1-s1", "coefficient", Role.use, 40),
          m("m3", "v1-s1", "exponent", Role.teach, 12, 3), m("m4", "v1-s1", "exponent", Role.use, 45)]
    edges, _ = run_edges(ms, concepts, tmp_path)
    assert edges == []


def test_definitions_add_edges_and_support_raises_scores(tmp_path):
    concepts = [concept("node", 1, 10, "v1-s1"),
                concept("linked_list", 2, 10, "v2-s1", definition="A chain of node objects linked by pointers.")]
    ms = [m("m1", "v1-s1", "node", Role.teach, 10, 3), m("m2", "v2-s1", "linked list", Role.teach, 10, 3)]
    edges, _ = run_edges(ms, concepts, tmp_path)
    assert [(e.prereq, e.target, e.probability) for e in edges] == [("node", "linked_list", 0.6)]
    ms += [m("m3", "v2-s1", "node", Role.use, 30, 1), m("m4", "v3-s1", "linked list", Role.teach, 1, 3),
           m("m5", "v3-s1", "node", Role.use, 30, 1)]
    edges, _ = run_edges(ms, concepts, tmp_path)
    assert edges[0].support == 2 and edges[0].probability == 0.7


def test_transitive_edges_and_hub_fan_out_are_pruned(tmp_path):
    concepts = [concept("alpha", 1, 1, "v1-s1"), concept("beta", 1, 150, "v1-s2"), concept("gamma", 2, 1, "v2-s1")]
    ms = [m("m1", "v1-s1", "alpha", Role.teach, 1, 3), m("m2", "v1-s2", "beta", Role.teach, 150, 3),
          m("m3", "v1-s2", "alpha", Role.use, 160), m("m4", "v2-s1", "gamma", Role.teach, 1, 3),
          m("m5", "v2-s1", "beta", Role.use, 20), m("m6", "v2-s1", "alpha", Role.use, 30)]
    edges, _ = run_edges(ms, concepts, tmp_path)
    assert {(e.prereq, e.target) for e in edges} == {("alpha", "beta"), ("beta", "gamma")}
    pruned = json.loads((tmp_path / "00_edges.pruned.json").read_text())
    assert pruned[0]["prereq"] == "alpha" and pruned[0]["target"] == "gamma" and "implied by" in pruned[0]["reason"]
    hub = [concept("hub", 1, 1, "v1-s1")] + [concept(f"t{i}", 2, i, "v2-s1") for i in range(5)]
    ms = [m("m0", "v1-s1", "hub", Role.teach, 1, 3)] + [m(f"t{i}", "v2-s1", f"t{i}", Role.teach, i, 3) for i in range(5)] \
        + [m("u", "v2-s1", "hub", Role.use, 50)]
    edges, _ = run_edges(ms, hub, tmp_path, max_dependents=3)
    assert len(edges) == 3
    edges, _ = run_edges(ms, hub, tmp_path, max_dependents=3, min_probability=0.9)
    assert edges == []


# ---- calibrate and layout ----

def test_calibrate_cuts_cycles_titles_segments_and_counts(tmp_path):
    concepts = [concept("a", 1, 1, "v1-s1", importance=3), concept("b", 2, 1, "v2-s1"), concept("c", 3, 1, "v3-s1")]
    edges = [Edge(prereq="a", target="b", probability=0.85), Edge(prereq="b", target="c", probability=0.7),
             Edge(prereq="c", target="a", probability=0.55)]
    ctx = PipelineContext(run_dir=tmp_path, params={"enforce_at": 0.8})
    g = get_stage("calibrate.basic").run(ctx, videos=VIDEOS, segments=SEGS, concepts=concepts, edges=edges)
    assert isinstance(g, CourseGraph) and g.version == "0.2"
    assert {(e.prereq, e.target) for e in g.edges} == {("a", "b"), ("b", "c")}
    assert next(e for e in g.edges if e.prereq == "a").status == EdgeStatus.enforced
    assert g.stats["cycles_cut"] == 1 and g.stats["edges"] == 2 and g.stats["isolated"] == 0
    assert g.segment("v1-s1").title == "A" and g.segment("v1-s2").title == ""
    assert json.loads((tmp_path / "00_calibrate.cycles.json").read_text())[0]["prereq"] == "c"


def test_layout_groups_follow_course_order_and_views_are_capped(tmp_path):
    concepts = [concept(f"c{i}", 1 + i % 3, i, f"v{1 + i % 3}-s1") for i in range(12)] + \
               [concept("assumed", 0, None, None, taught=False)]
    edges = [Edge(prereq="c0", target="c1", probability=0.7), Edge(prereq="assumed", target="c2", probability=0.6, kind=EdgeKind.external)]
    g = CourseGraph(course_id="x", playlist_id="x", videos=VIDEOS, segments=SEGS, concepts=concepts, edges=edges)
    layout = get_stage("layout.layered").run(PipelineContext(run_dir=tmp_path, params={"max_per_row": 2, "max_nodes_per_view": 5}), graph=g)
    assert [grp.id for grp in layout.groups] == [0, 1, 2, 3]
    assert layout.groups[0].title.startswith("Assumed") and layout.groups[1].title == "One"
    ys = [grp.y for grp in layout.groups]
    assert ys == sorted(ys) and layout.height > layout.groups[-1].y
    by = {n.id: n for n in layout.nodes}
    for grp in layout.groups:
        for nid in grp.node_ids:
            n = by[nid]
            assert grp.x <= n.x <= grp.x + grp.w and grp.y <= n.y <= grp.y + grp.h and n.group == grp.id
    assert max(n.row for n in layout.nodes) >= 1                      # rows wrapped at 2
    assert by["c1"].depth == 1 and by["c0"].depth == 0
    views = {v.id: v for v in layout.views}
    assert set(views) == {"all", "unit-1", "unit-2", "unit-3"} and len(views["all"].node_ids) == 13
    assert all(len(v.node_ids) <= 5 for v in layout.views if v.id != "all")
    assert "c0" in views["unit-2"].node_ids                            # a prerequisite from another unit
    again = get_stage("layout.layered").run(PipelineContext(run_dir=tmp_path, params={"max_per_row": 2, "max_nodes_per_view": 5}), graph=g)
    assert again.model_dump() == layout.model_dump()
