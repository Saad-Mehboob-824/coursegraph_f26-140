import importlib.util
import json
from pathlib import Path
import pytest
from contracts import Mention, Role, load_artifact
from modules.compiler import compile_playlist


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path("eval/gold") / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


label, score = load("label"), load("score")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    run = tmp_path_factory.mktemp("tiny_ds")
    compile_playlist("configs/pipeline.dev.yaml", "fixtures/playlists/tiny_ds.json", run)
    return run


def session(run, gold, answers):
    """Run label.py with typed answers; returns everything it printed."""
    feed, printed = iter(answers), []
    label.main(["--run", str(run), "--gold", str(gold)], ask=lambda _: next(feed), out=printed.append)
    return printed


def test_labelling_session_saves_concepts_roles_and_pairs(run, tmp_path):
    gold_path = tmp_path / "tiny_ds.json"
    session(run, gold_path, ["array:t", "n",
                             "accept", "- array", "pointer > array", "recursion:f", "n",
                             "q"])
    gold = json.loads(gold_path.read_text())
    assert gold["playlist_id"] == "tiny_ds"
    s1, s2, s3 = (gold["segments"][k] for k in ("v1-s1", "v1-s2", "v1-s3"))
    assert s1 == {"done": True, "concepts": [{"name": "array", "role": "teach"}], "prereqs": []}
    assert {c["name"] for c in s2["concepts"]} == {"pointer", "recursion"}
    assert s2["prereqs"] == [["pointer", "array"]] and s2["done"]
    assert not s3["done"]


def test_next_session_resumes_and_can_go_back(run, tmp_path):
    gold_path = tmp_path / "tiny_ds.json"
    session(run, gold_path, ["array:t", "n", "q"])
    printed = session(run, gold_path, ["big o:x", "big o:teach", "b", "q"])
    shown = [line for line in printed if line.startswith("=== ")]
    assert shown[0].startswith("=== v1-s2") and shown[1].startswith("=== v1-s1")
    assert any("role must be" in line for line in printed)
    gold = json.loads(gold_path.read_text())
    assert gold["segments"]["v1-s2"]["concepts"] == [{"name": "big o", "role": "teach"}]
    assert not gold["segments"]["v1-s2"]["done"]          # went back without finishing it


def mention(i, seg, name, role):
    return Mention(id=f"m{i}", segment_id=seg, concept_name=name, quote="q", time=0, role=role)


def test_precision_recall_f1_by_hand():
    run = [mention(1, "s1", "Array", Role.teach), mention(2, "s2", "pointer", Role.use),
           mention(3, "s2", "linked list", Role.teach), mention(4, "s2", "node", Role.use),
           mention(5, "s3", "stack", Role.teach)]                       # s3 is not labelled
    gold = {"segments": {
        "s1": {"done": True, "concepts": [{"name": "array", "role": "teach"}], "prereqs": []},
        "s2": {"done": True, "concepts": [{"name": "linked list", "role": "teach"},
                                          {"name": "node", "role": "teach"},
                                          {"name": "pointer", "role": "use"},
                                          {"name": "value", "role": "use"}], "prereqs": []},
        "s3": {"done": False, "concepts": [], "prereqs": []}}}
    r = score.score(run, gold)
    assert r["segments_scored"] == 2
    assert r["mentions"] == {"precision": 1.0, "recall": 0.8, "f1": 0.889, "run": 4, "gold": 5, "both": 4}
    assert (r["roles"]["precision"], r["roles"]["recall"], r["roles"]["f1"]) == (0.75, 0.6, 0.667)
    assert r["by_role"]["teach"]["both"] == 2 and r["by_role"]["use"]["recall"] == 0.5


def test_aliases_map_run_names_to_gold_names():
    run = [mention(1, "s1", "big O notation", Role.teach)]
    gold = {"aliases": {"big o notation": "big o"}, "segments": {
        "s1": {"done": True, "concepts": [{"name": "big o", "role": "teach"}], "prereqs": []}}}
    assert score.score(run, gold)["roles"]["f1"] == 1.0


def test_score_command_on_a_run_against_its_own_labels(run, tmp_path):
    mentions = load_artifact("mentions", sorted(run.glob("*_mentions.json"))[-1])
    gold = {"playlist_id": "tiny_ds", "segments": {}}
    for m in mentions:
        seg = gold["segments"].setdefault(m.segment_id, {"done": True, "concepts": [], "prereqs": []})
        seg["concepts"].append({"name": m.concept_name, "role": m.role.value})
    (tmp_path / "g.json").write_text(json.dumps(gold))
    printed = []
    assert score.main(["--run", str(run), "--gold", str(tmp_path / "g.json")], out=printed.append) == 0
    assert printed[0].startswith("segments scored: 8 of 8")
    assert printed[2].split()[1:4] == ["1.00", "1.00", "1.00"]
