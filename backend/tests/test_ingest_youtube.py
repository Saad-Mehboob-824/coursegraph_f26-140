import json
from pathlib import Path
import httpx
import pytest
from modules.compiler.stage import PipelineContext, get_stage
from modules.compiler.stages.ingest import youtube
from modules.compiler.stages.calibrate.basic import playlist_id_of

FIX = Path("fixtures/youtube")
URL = "https://www.youtube.com/playlist?list=PLtestDS0001"


def recorded_api(calls: list, status: int = 200):
    """Serve the saved replies by endpoint and page, and remember every request."""
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url)
        assert request.url.params["key"] == "test-key"
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "The request cannot be completed because you have exceeded your quota."}})
        endpoint = request.url.path.rsplit("/", 1)[-1]
        if endpoint == "playlistItems":
            endpoint += "_page2" if request.url.params.get("pageToken") else "_page1"
        return httpx.Response(200, json=json.loads((FIX / f"{endpoint}.json").read_text()))
    return httpx.MockTransport(handler)


@pytest.fixture
def api(monkeypatch, tmp_path):
    calls: list = []
    monkeypatch.setenv("YOUTUBE_API_KEY", "test-key")
    monkeypatch.setattr(youtube, "TRANSPORT", recorded_api(calls))
    monkeypatch.setattr(youtube, "CACHE_DIR", tmp_path / "cache")
    return calls


def ingest(tmp_path, **params):
    ctx = PipelineContext(run_dir=tmp_path, playlist_path=Path(URL), params=params)
    return get_stage("ingest.youtube").run(ctx)


def test_videos_come_in_playlist_order_with_durations(api, tmp_path):
    videos = ingest(tmp_path)
    assert [v.id for v in videos] == ["arrAy000001", "linkedLst02", "stAcks00004"]
    assert [v.position for v in videos] == [0, 1, 2]
    assert [v.duration_s for v in videos] == [3723.0, 605.0, 45.0]
    assert videos[1].title == "Lecture 2: Linked lists"


def test_deleted_video_is_skipped_and_both_pages_are_read(api, tmp_path):
    videos = ingest(tmp_path)
    assert "deletedVid3" not in {v.id for v in videos}
    assert sum(1 for u in api if u.path.endswith("playlistItems")) == 2


def test_rerun_uses_the_cache_and_makes_no_calls(api, tmp_path):
    first = ingest(tmp_path)
    n = len(api)
    assert ingest(tmp_path) == first and len(api) == n
    ingest(tmp_path, refresh=True)
    assert len(api) > n


def test_max_videos_keeps_the_first_ones(api, tmp_path):
    assert [v.id for v in ingest(tmp_path, max_videos=2)] == ["arrAy000001", "linkedLst02"]


def test_playlist_param_wins_over_the_job(api, tmp_path):
    ctx = PipelineContext(run_dir=tmp_path, playlist_path=None, params={"playlist": "PLtestDS0001"})
    assert len(get_stage("ingest.youtube").run(ctx)) == 3


def test_api_error_message_reaches_the_user(monkeypatch, tmp_path):
    monkeypatch.setenv("YOUTUBE_API_KEY", "test-key")
    monkeypatch.setattr(youtube, "TRANSPORT", recorded_api([], status=403))
    monkeypatch.setattr(youtube, "CACHE_DIR", tmp_path / "cache")
    with pytest.raises(RuntimeError, match="403.*quota"):
        ingest(tmp_path)


def test_missing_key_is_explained(monkeypatch, tmp_path):
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    monkeypatch.setattr(youtube, "ROOT", tmp_path)          # no .env there
    monkeypatch.setattr(youtube, "CACHE_DIR", tmp_path / "cache")
    with pytest.raises(RuntimeError, match="YOUTUBE_API_KEY"):
        ingest(tmp_path)


@pytest.mark.parametrize("ref", [
    URL,
    "https://www.youtube.com/watch?v=arrAy000001&list=PLtestDS0001&index=2",
    "PLtestDS0001",
    str(Path(URL)),                     # what the pipeline hands over on Windows
])
def test_playlist_id_from_url_or_id(ref):
    assert youtube.playlist_id_from(ref) == "PLtestDS0001"


def test_not_a_playlist_is_rejected():
    with pytest.raises(ValueError):
        youtube.playlist_id_from("hello")


@pytest.mark.parametrize("iso,seconds", [
    ("PT1H2M3S", 3723), ("PT45S", 45), ("PT10M", 600), ("P0D", 0), ("P1DT1S", 86401)])
def test_parse_duration(iso, seconds):
    assert youtube.parse_duration(iso) == seconds


def test_calibrate_reads_playlist_id_from_fixture_or_url():
    assert playlist_id_of(Path("fixtures/playlists/tiny_ds.json")) == "tiny_ds"
    assert playlist_id_of(Path(URL)) == "PLtestDS0001"
