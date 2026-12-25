"""The agent: routing, Phase 7 integration (mocked + the temporary mock backend), failure and evidence handling."""
import pytest

from video_agent.agent import VideoRAGAgent
from video_agent.exceptions import BackendError, InvalidRequestError
from video_agent.mock_rag import MockVideoRAG
from video_agent.models import Evidence, VideoContext

from .helpers import FakeBackend, make_settings, result, seg, write_processed_data

CCTV = {"embeddings", "tracks", "events", "plates"}
LECTURE = {"embeddings", "transcript", "lecture_text"}


def agent_for(tmp_path, backend, **agent_cfg):
    return VideoRAGAgent(make_settings(tmp_path, agent=agent_cfg), backend)


def ctx(vtype="cctv", arts=None, vid="v1"):
    return VideoContext(vid, vtype, set(CCTV if arts is None else arts), [vid] if vid else [])


# -------------------------------------------------------------- routing --
def test_lecture_query_goes_to_transcript_and_visual_and_passes_video_id(tmp_path):
    fb = FakeBackend(result([seg(start=325.4, end=348.7)]))
    r = agent_for(tmp_path, fb).run("Where does the professor explain normalization?", ctx("lecture", LECTURE, "lec1"))
    call = fb.calls[0]
    assert call.video_id == "lec1" and call.category == "lecture_understanding" and call.mode == "answer"
    assert call.sources == ["transcript", "visual", "lecture_text"] and call.event_types is None
    assert r.status == "ok" and r.category == "lecture_understanding" and r.video_id == "lec1"
    assert r.tools_used == ["transcript_retrieval", "visual_retrieval", "ocr_retrieval"]


def test_cctv_movement_query_uses_event_trajectory_object_tools_and_event_hint(tmp_path):
    fb = FakeBackend(result([seg(start=12.4, end=14.1)]))
    r = agent_for(tmp_path, fb).run("When did a car turn left?", ctx())
    assert fb.calls[0].sources[:3] == ["event", "trajectory", "object"] and fb.calls[0].event_types == ["left_turn"]
    assert r.category == "movement_analysis" and r.status == "ok"


def test_only_required_tools_are_invoked(tmp_path):
    fb = FakeBackend(result([seg()]))
    agent_for(tmp_path, fb).run("Explain normalization", ctx("lecture", LECTURE))
    assert "plate" not in fb.calls[0].sources and "object" not in fb.calls[0].sources


def test_plate_query_without_plate_data_reports_skipped_tool_and_uses_alternatives(tmp_path):
    fb = FakeBackend(result([seg()]))
    r = agent_for(tmp_path, fb).run("What is the license plate of the car?", ctx(arts={"tracks", "embeddings"}))
    assert "plate_retrieval" not in r.tools_used and r.tools_skipped[0]["tool"] == "plate_retrieval"
    assert fb.calls[0].sources == ["object", "visual"]


def test_no_usable_data_returns_no_tools_available_without_calling_phase7(tmp_path):
    fb = FakeBackend(result([seg()]))
    r = agent_for(tmp_path, fb).run("Explain normalization", ctx("lecture", set()))
    assert r.status == "no_tools_available" and not fb.calls and "not available" in r.answer


def test_category_override_and_explicit_sources(tmp_path):
    fb = FakeBackend(result([seg()]))
    a = agent_for(tmp_path, fb)
    r = a.run("anything at all", ctx(), category="license_plate")
    assert r.category == "license_plate" and r.classification["method"] == "override"
    r2 = a.run("anything", ctx(arts={"transcript"}), sources=["plate", "transcript"])
    assert r2.tools_used == ["transcript_retrieval"] and r2.tools_skipped[0]["tool"] == "plate_retrieval"


# --------------------------------------------------------- response shape --
def test_response_has_answer_timestamps_video_ids_and_evidence(tmp_path):
    fb = FakeBackend(result([seg("v1", 3725.0, 3730.5, 0.9, "car turns")],
                            [Evidence("event", "v1", 3725.0, "left turn", track_id=7)], answer="It turns at 01:02:05."))
    d = agent_for(tmp_path, fb).run("When did a car turn left?", ctx()).to_dict()
    for key in ("request_id", "query", "video_id", "video_ids", "status", "answer", "timestamps", "segments", "evidence",
                "category", "tools_used", "warnings", "backend", "latency_ms"):
        assert key in d
    assert d["answer"] == "It turns at 01:02:05." and d["video_ids"] == ["v1"]
    ts = d["timestamps"][0]
    assert ts["start_timestamp"] == "01:02:05" and ts["end_timestamp"] == "01:02:10" and ts["video_id"] == "v1"
    assert d["evidence"][0]["track_id"] == 7 and d["backend"] == {"name": "fake", "mock": False}


def test_timestamps_are_ranked_deduplicated_and_limited(tmp_path):
    segs = [seg(start=5, end=6, score=0.2), seg(start=1, end=2, score=0.9), seg(start=1.01, end=2.01, score=0.8)] + \
           [seg(start=10 + i, end=11 + i, score=0.1) for i in range(20)]
    r = agent_for(tmp_path, FakeBackend(result(segs)), max_timestamps=5).run("when did a car stop", ctx())
    assert len(r.timestamps) == 5 and r.timestamps[0]["start_time"] == 1
    assert sum(1 for t in r.timestamps if round(t["start_time"]) == 1) == 1


def test_evidence_timestamps_used_when_no_segments(tmp_path):
    fb = FakeBackend(result([], [Evidence("plate", "v1", 20.0, "MH12AB1234")]))
    assert agent_for(tmp_path, fb).run("license plate", ctx()).timestamps[0]["start_time"] == 20.0


def test_search_mode_returns_no_answer(tmp_path):
    fb = FakeBackend(result([seg()]))
    r = agent_for(tmp_path, fb).run("car stops", ctx(), mode="search")
    assert r.mode == "search" and r.answer is None and r.segments and fb.calls[0].mode == "search"


# ------------------------------------------------------ failures / evidence --
def test_backend_error_then_fallback_succeeds(tmp_path):
    fb = FakeBackend(script=[BackendError("gpu out of memory"), result([seg()])])
    r = agent_for(tmp_path, fb).run("when did a car turn left", ctx())
    assert r.status == "ok" and len(fb.calls) == 2 and any("retried" in w for w in r.warnings)
    assert len(fb.calls[1].sources) > len(fb.calls[0].sources)


def test_persistent_backend_failure_is_graceful_and_leaks_nothing(tmp_path):
    fb = FakeBackend(BackendError("secret internal detail /srv/x"))
    r = agent_for(tmp_path, fb).run("when did a car turn left", ctx())
    assert r.status == "backend_error" and "secret" not in (r.answer or "") and r.timestamps == []
    r2 = agent_for(tmp_path, FakeBackend(RuntimeError("kaboom"))).run("when did a car turn left", ctx())
    assert r2.status == "backend_error"                          # unexpected exceptions are contained too


def test_empty_result_retries_wider_then_reports_insufficient_evidence(tmp_path):
    fb = FakeBackend(result([], [], answer=None, confidence=0.0))
    r = agent_for(tmp_path, fb).run("when did a car turn left", ctx())
    assert r.status == "insufficient_evidence" and len(fb.calls) == 2
    assert "couldn't find enough evidence" in r.answer and "event" in r.answer
    assert r.segments == [] and r.evidence == []


def test_empty_then_wider_search_finds_something(tmp_path):
    fb = FakeBackend(script=[result([], []), result([seg()])])
    r = agent_for(tmp_path, fb).run("when did a car turn left", ctx())
    assert r.status == "ok" and any("widened" in w for w in r.warnings)


def test_backend_insufficient_flag_and_low_confidence_are_respected(tmp_path):
    fb = FakeBackend(result([seg()], answer="weak guess", insufficient=True))
    assert agent_for(tmp_path, fb).run("when did a car stop", ctx()).status == "insufficient_evidence"
    fb2 = FakeBackend(result([seg()], confidence=0.1))
    assert agent_for(tmp_path, fb2, min_confidence=0.5).run("when did a car stop", ctx()).status == "insufficient_evidence"
    assert agent_for(tmp_path, FakeBackend(result([seg()], confidence=0.1))).run("when did a car stop", ctx()).status == "ok"


def test_fallbacks_can_be_disabled(tmp_path):
    fb = FakeBackend(result([], []))
    agent_for(tmp_path, fb, fallback_on_empty=False).run("when did a car turn left", ctx())
    assert len(fb.calls) == 1


def test_invalid_requests_are_rejected(tmp_path):
    a = agent_for(tmp_path, FakeBackend(result([seg()])))
    for kwargs in ({"query": "   "}, {"query": "x" * 5000}, {"query": "ok", "sources": ["bogus"]},
                   {"query": "ok", "category": "bogus"}, {"query": "ok", "mode": "chat"}):
        with pytest.raises(InvalidRequestError):
            a.run(kwargs.pop("query"), ctx(), **kwargs)


# --------------------------------- with the temporary mock (real files) ----
def test_agent_with_mock_backend_end_to_end_on_stored_phase5_data(tmp_path):
    s = make_settings(tmp_path)
    write_processed_data(tmp_path, "vid1", plates=True, lecture=True, transcript=True)
    a = VideoRAGAgent(s, MockVideoRAG(s.paths))
    r = a.run("When did the car turn left?", ctx("cctv", CCTV, "vid1"))
    assert r.status == "ok" and r.backend["mock"] is True and r.timestamps[0]["start_timestamp"] == "00:00:12"
    assert r.evidence[0]["track_id"] == 7 and any("MOCK" in w for w in r.warnings)
    r = a.run("What is the license plate MH12AB1234?", ctx("cctv", CCTV, "vid1"))
    assert r.category == "license_plate" and r.evidence[0]["type"] == "plate"
    r = a.run("Explain normalization", ctx("lecture", LECTURE | {"transcript"}, "vid1"))
    assert r.status == "ok" and 325.4 in [x["start_time"] for x in r.timestamps]
    r = a.run("purple elephants dancing", ctx("cctv", CCTV, "vid1"))
    assert r.status == "insufficient_evidence"