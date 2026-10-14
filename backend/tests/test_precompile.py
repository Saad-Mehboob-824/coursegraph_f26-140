import importlib.util
from pathlib import Path
import pytest
from modules.compiler import GpuUnavailable

spec = importlib.util.spec_from_file_location("precompile", Path("scripts/precompile.py"))
precompile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(precompile)


def run(tmp_path, *extra):
    (tmp_path / "list.txt").write_text("# eval set\nfixtures/playlists/tiny_ds.json  # the fixture\n\n")
    printed = []
    code = precompile.main(["--playlists", str(tmp_path / "list.txt"), "--config",
                            "configs/pipeline.dev.yaml", "--runs", str(tmp_path / "runs"), *extra],
                           out=printed.append)
    return code, printed


def test_compiles_each_playlist_into_runs_by_playlist_id(tmp_path):
    code, printed = run(tmp_path)
    assert code == 0 and (tmp_path / "runs" / "tiny_ds" / "08_graph.json").exists()
    assert any(line.startswith("tiny_ds: 7 concepts") for line in printed)


def test_finished_playlists_are_skipped_unless_forced(tmp_path):
    run(tmp_path)
    _, printed = run(tmp_path)
    assert printed[0].startswith("skip fixtures/playlists/tiny_ds.json")
    _, printed = run(tmp_path, "--force")
    assert printed[0].startswith("compile")


def test_stops_cleanly_when_the_lab_is_off(tmp_path, monkeypatch):
    def lab_off(*a):
        raise GpuUnavailable("HTTP 530")
    monkeypatch.setattr(precompile, "compile_playlist", lab_off)
    code, printed = run(tmp_path)
    assert code == 2 and "STOPPED" in printed[-1]
