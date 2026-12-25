"""HTTP API tests (FastAPI TestClient). Skipped automatically if fastapi / httpx / python-multipart are not installed.

    pip install fastapi "uvicorn[standard]" python-multipart httpx pytest
"""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")

from fastapi.testclient import TestClient  # noqa: E402

from video_agent.api.app import create_app  # noqa: E402
from video_agent.mock_rag import MockVideoRAG  # noqa: E402
from video_agent.processing import ProcessingManager  # noqa: E402
from video_agent.service import VideoAgentService  # noqa: E402
from video_agent.video_store import VideoStore  # noqa: E402

from .helpers import FakeStage, make_settings, make_video, write_processed_data  # noqa: E402


def build(tmp_path, fail=False, auto=True):
    s = make_settings(tmp_path, pipeline={"auto_process": auto, "stages": {"cctv": ["frames"], "lecture": ["frames"],
                                                                           "general": ["frames"]}})
    store = VideoStore(s.paths.resolve("storage_root"))
    stage = FakeStage("frames", required=True, fail="decoder crashed" if fail else None,
                      write=lambda ctx: write_processed_data(tmp_path, ctx.video_id, plates=True, lecture=True,
                                                             transcript=True))
    svc = VideoAgentService(s, MockVideoRAG(s.paths), store, ProcessingManager(s, store, None, {"frames": stage}))
    return TestClient(create_app(s, svc))


def video(tmp_path, name="v.mp4", n=30):
    return make_video(tmp_path / name, n).read_bytes()


def up(client, data, name="cam.mp4", **form):
    return client.post("/upload", files={"file": (name, data, "video/mp4")}, data=form)


def test_health(tmp_path):
    with build(tmp_path) as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["services"]["rag_backend"]["mock"] is True
        assert "x-request-id" in r.headers


def test_upload_status_and_listing(tmp_path):
    with build(tmp_path) as c:
        r = up(c, video(tmp_path), video_type="cctv")
        assert r.status_code == 201
        body = r.json()
        vid = body["video"]["video_id"]
        assert body["processing_started"] and body["duplicate"] is False and body["video"]["status"] == "completed"
        d = c.get(f"/videos/{vid}").json()
        assert d["status"] == "completed" and "events" in d["artifacts"] and d["stages"]["frames"]["status"] == "completed"
        lst = c.get("/videos").json()
        assert lst["count"] == 1 and lst["videos"][0]["video_id"] == vid
        assert c.get("/videos?status=failed").json()["count"] == 0


def test_duplicate_upload_is_200_and_not_reprocessed(tmp_path):
    with build(tmp_path) as c:
        data = video(tmp_path)
        first = up(c, data, video_type="cctv").json()
        again = up(c, data, "renamed.mp4", video_type="cctv")
        assert again.status_code == 200 and again.json()["duplicate"] is True
        assert again.json()["video"]["video_id"] == first["video"]["video_id"]
        assert c.get("/videos").json()["count"] == 1


def test_invalid_uploads(tmp_path):
    with build(tmp_path) as c:
        assert up(c, b"hello", "notes.txt").status_code == 415
        r = up(c, b"this is not a video at all, just text", "fake.mp4")
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_upload"
        assert up(c, b"", "empty.mp4").status_code == 400
        assert up(c, video(tmp_path), "ok.mp4", video_type="podcast").status_code == 400
        assert c.post("/upload").status_code == 422
        assert c.get("/videos").json()["count"] == 0


def test_unknown_video_and_invalid_id(tmp_path):
    with build(tmp_path) as c:
        r = c.get("/videos/does_not_exist")
        assert r.status_code == 404 and r.json()["error"]["code"] == "video_not_found" and r.json()["error"]["request_id"]
        assert c.get("/videos/bad id with spaces").status_code in (404, 422)
        assert c.post("/ask", json={"query": "hi", "video_id": "nope"}).status_code == 404
        assert c.post("/videos/nope/process").status_code == 404


def test_ask_returns_answer_timestamps_evidence(tmp_path):
    with build(tmp_path) as c:
        vid = up(c, video(tmp_path), video_type="cctv").json()["video"]["video_id"]
        r = c.post("/ask", json={"query": "When did the car turn left?", "video_id": vid})
        assert r.status_code == 200
        b = r.json()
        assert b["status"] == "ok" and b["answer"] and b["video_id"] == vid and b["category"] == "movement_analysis"
        assert b["timestamps"][0]["start_timestamp"] == "00:00:12" and b["evidence"][0]["track_id"] == 7
        assert b["tools_used"] and b["backend"]["mock"] is True and b["latency_ms"] >= 0


def test_search_has_no_answer_and_respects_top_k(tmp_path):
    with build(tmp_path) as c:
        vid = up(c, video(tmp_path), video_type="cctv").json()["video"]["video_id"]
        b = c.post("/search", json={"query": "car", "video_id": vid, "top_k": 1}).json()
        assert b["mode"] == "search" and b["answer"] is None and len(b["segments"]) <= 1


def test_ask_without_video_id_searches_all_videos_and_insufficient_evidence_is_explained(tmp_path):
    with build(tmp_path) as c:
        assert c.post("/ask", json={"query": "anything"}).status_code == 409          # nothing processed yet
        up(c, video(tmp_path), video_type="cctv")
        b = c.post("/ask", json={"query": "purple elephants dancing"}).json()
        assert b["status"] == "insufficient_evidence" and "couldn't find enough evidence" in b["answer"]


def test_ask_before_processing_is_409_and_failed_processing_is_reported(tmp_path):
    with build(tmp_path, auto=False) as c:
        vid = up(c, video(tmp_path), video_type="cctv").json()["video"]["video_id"]
        r = c.post("/ask", json={"query": "hello", "video_id": vid})
        assert r.status_code == 409 and r.json()["error"]["code"] == "video_not_ready"
        started = c.post(f"/videos/{vid}/process")
        assert started.status_code == 202 and c.get(f"/videos/{vid}").json()["status"] == "completed"
    with build(tmp_path / "f", fail=True) as c:
        vid = up(c, video(tmp_path, "f.mp4"), video_type="cctv").json()["video"]["video_id"]
        d = c.get(f"/videos/{vid}").json()
        assert d["status"] == "failed" and "decoder crashed" in d["error"]
        assert c.post("/ask", json={"query": "hello", "video_id": vid}).status_code == 409


def test_request_validation(tmp_path):
    with build(tmp_path) as c:
        for body in ({"query": ""}, {"query": "   "}, {"query": "ok", "top_k": 0}, {"query": "ok", "top_k": 1000},
                     {"query": "ok", "sources": ["bogus"]}, {"query": "ok", "category": "bogus"},
                     {"query": "ok", "video_id": "bad id!"}, {"query": "ok", "unexpected": 1}, {}):
            r = c.post("/ask", json=body)
            assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error", body


def test_docs_and_openapi_are_available(tmp_path):
    with build(tmp_path) as c:
        assert c.get("/docs").status_code == 200
        paths = c.get("/openapi.json").json()["paths"]
        for p in ("/upload", "/videos", "/videos/{video_id}", "/search", "/ask", "/health"):
            assert p in paths