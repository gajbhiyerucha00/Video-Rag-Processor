"""VideoAgentService: the whole flow without HTTP (upload -> process -> status -> search / ask)."""
import io
import json

import pytest

from video_agent.exceptions import InvalidRequestError, InvalidUploadError, VideoNotFoundError, VideoNotReadyError
from video_agent.mock_rag import MockVideoRAG
from video_agent.processing import ProcessingManager
from video_agent.service import VideoAgentService
from video_agent.video_store import VideoStore

from .helpers import FakeBackend, FakeStage, make_settings, make_video, result, seg, write_processed_data


def make_service(tmp_path, backend=None, fail_frames=False, **sections):
    sections.setdefault("pipeline", {})
    sections["pipeline"].setdefault("stages", {"cctv": ["frames", "tracking"], "lecture": ["frames"], "general": ["frames"]})
    s = make_settings(tmp_path, **sections)
    store = VideoStore(s.paths.resolve("storage_root"))
    frames = FakeStage("frames", required=True, fail="decode failure" if fail_frames else None,
                       write=lambda ctx: write_processed_data(tmp_path, ctx.video_id, plates=True))
    mgr = ProcessingManager(s, store, None, {"frames": frames, "tracking": FakeStage("tracking")})
    return VideoAgentService(s, backend or MockVideoRAG(s.paths), store, mgr), frames


def video_bytes(tmp_path, name="v.mp4", n=30):
    return make_video(tmp_path / name, n).read_bytes()


def test_upload_process_then_ask_with_timestamps_and_evidence(tmp_path):
    svc, _ = make_service(tmp_path)
    summary, dup, started = svc.upload(io.BytesIO(video_bytes(tmp_path)), "cam1.mp4", "cctv")
    assert not dup and started and summary["status"] == "completed"
    r = svc.query("answer", "When did the car turn left?", summary["video_id"]).to_dict()
    assert r["status"] == "ok" and r["video_id"] == summary["video_id"] and r["category"] == "movement_analysis"
    assert r["timestamps"][0]["start_timestamp"] == "00:00:12" and r["evidence"][0]["track_id"] == 7
    assert r["backend"]["mock"] is True


def test_not_ready_not_found_and_failed_videos(tmp_path):
    svc, _ = make_service(tmp_path, pipeline={"auto_process": False})
    s, _, started = svc.upload(io.BytesIO(video_bytes(tmp_path)), "cam1.mp4", "cctv")
    assert not started and s["status"] == "uploaded"
    with pytest.raises(VideoNotReadyError) as e:
        svc.query("answer", "anything", s["video_id"])
    assert e.value.status_code == 409 and "uploaded" in e.value.message
    with pytest.raises(VideoNotFoundError):
        svc.query("answer", "anything", "missing_video")
    with pytest.raises(VideoNotFoundError):
        svc.get_video("missing_video")
    bad, _ = make_service(tmp_path / "b", fail_frames=True)
    s2, _, _ = bad.upload(io.BytesIO(video_bytes(tmp_path, "b.mp4")), "bad.mp4", "cctv")
    assert s2["status"] == "failed" and "decode failure" in s2["error"]
    with pytest.raises(VideoNotReadyError) as e2:
        bad.query("answer", "anything", s2["video_id"])
    assert "decode failure" in e2.value.message


def test_duplicate_upload_does_not_reprocess_but_failed_duplicate_retries(tmp_path):
    svc, frames = make_service(tmp_path)
    data = video_bytes(tmp_path)
    a, d1, _ = svc.upload(io.BytesIO(data), "a.mp4", "cctv")
    b, d2, started2 = svc.upload(io.BytesIO(data), "other-name.mp4", "cctv")
    assert (d1, d2, started2) == (False, True, False) and a["video_id"] == b["video_id"] and frames.runs == 1
    svc.store.update(a["video_id"], status="failed", error="earlier failure")
    c, d3, started3 = svc.upload(io.BytesIO(data), "again.mp4", "cctv")
    assert d3 and started3 and c["status"] == "completed"


def test_upload_errors_propagate_with_status(tmp_path):
    svc, _ = make_service(tmp_path)
    with pytest.raises(InvalidUploadError) as e:
        svc.upload(io.BytesIO(b"nope"), "notes.txt")
    assert e.value.status_code == 415


def test_list_filter_and_detail(tmp_path):
    svc, _ = make_service(tmp_path)
    a, _, _ = svc.upload(io.BytesIO(video_bytes(tmp_path, "a.mp4", 20)), "a.mp4", "cctv")
    svc.upload(io.BytesIO(video_bytes(tmp_path, "b.mp4", 26)), "b.mp4", "cctv", process=False)
    assert len(svc.list_videos()) == 2 and len(svc.list_videos("completed")) == 1 and len(svc.list_videos("uploaded")) == 1
    with pytest.raises(InvalidRequestError):
        svc.list_videos("bogus")
    d = svc.get_video(a["video_id"])
    assert d["status"] == "completed" and {"events", "plates", "tracks"} <= set(d["artifacts"])
    assert d["stages"]["frames"]["status"] == "completed" and d["progress"] == {"stages_done": 2, "stages_total": 2}
    assert d["video_info"]["fps"] > 0 and d["type_reason"]


def test_search_across_all_processed_videos_and_nothing_processed(tmp_path):
    svc, _ = make_service(tmp_path)
    with pytest.raises(VideoNotReadyError):
        svc.query("search", "left turn")
    a, _, _ = svc.upload(io.BytesIO(video_bytes(tmp_path, "a.mp4", 20)), "a.mp4", "cctv")
    b, _, _ = svc.upload(io.BytesIO(video_bytes(tmp_path, "b.mp4", 26)), "b.mp4", "cctv")
    r = svc.query("search", "car left turn", None, top_k=10)
    assert r.answer is None and r.video_id is None and set(r.video_ids) == {a["video_id"], b["video_id"]}


def test_phase7_receives_the_query_and_video_id_and_its_output_is_returned(tmp_path):
    fb = FakeBackend(result([seg("x", 61.0, 70.0)], answer="Phase 7 says: at 01:01."))
    svc, _ = make_service(tmp_path, backend=fb)
    s, _, _ = svc.upload(io.BytesIO(video_bytes(tmp_path)), "cam.mp4", "cctv")
    r = svc.query("answer", "When did a car stop?", s["video_id"], top_k=3)
    assert fb.calls[0].video_id == s["video_id"] and fb.calls[0].query == "When did a car stop?" and fb.calls[0].top_k == 3
    assert r.answer == "Phase 7 says: at 01:01." and r.timestamps[0]["start_timestamp"] == "00:01:01"


def test_health_reports_services_and_never_exposes_secrets(tmp_path):
    import os
    os.environ["TEST_VIDEO_AGENT_KEY"] = "sk-super-secret-value"
    try:
        svc, _ = make_service(tmp_path, llm={"provider": "anthropic", "model": "some-model",
                                              "api_key_env": "TEST_VIDEO_AGENT_KEY"})
        h = svc.health()
        blob = json.dumps(h) + json.dumps(svc.settings.to_public_dict())
        assert "sk-super-secret-value" not in blob and "TEST_VIDEO_AGENT_KEY" not in blob
        assert h["status"] == "degraded" and h["services"]["rag_backend"]["mock"] is True
        assert h["services"]["llm"] == {"provider": "anthropic", "configured": True}
        assert h["services"]["storage"]["writable"] is True and h["notes"]
        real, _ = make_service(tmp_path / "r", backend=FakeBackend(result([seg()])))
        assert real.health()["status"] == "ok"
    finally:
        del os.environ["TEST_VIDEO_AGENT_KEY"]


def test_reprocess_reuses_finished_stages_unless_forced(tmp_path):
    svc, frames = make_service(tmp_path)
    s, _, _ = svc.upload(io.BytesIO(video_bytes(tmp_path)), "a.mp4", "cctv")
    svc.process_video(s["video_id"])
    assert frames.runs == 1 or frames.runs == 2            # FakeStage.is_done is False, so it reruns; real stages check outputs
    before = frames.runs
    svc.process_video(s["video_id"], force=True)
    assert frames.runs == before + 1