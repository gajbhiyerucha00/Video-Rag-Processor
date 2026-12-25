"""Phase 7 contract: result normalisation, the adapter around VideoRAGPipeline, backend loading, the mock."""
import sys
import types

import pytest

from video_agent.config import Phase7Config
from video_agent.exceptions import BackendError, BackendUnavailableError
from video_agent.mock_rag import MockVideoRAG
from video_agent.models import RAGRequest, RAGResult
from video_agent.rag_interface import Phase7Adapter, load_backend, normalize_rag_result

from .helpers import make_settings, write_processed_data


# --------------------------------------------------------- normalisation --
def test_normalize_dict_with_standard_keys():
    r = normalize_rag_result({
        "answer": "It turns left at 00:12.",
        "segments": [{"video_id": "v1", "start_time": 12.4, "end_time": 14.1, "score": 0.9, "text": "turn"}],
        "evidence": [{"type": "event", "video_id": "v1", "timestamp": 12.4, "text": "left turn", "track_id": 7}],
        "confidence": 0.8}, "v1", "phase7")
    assert r.answer.startswith("It turns") and r.segments[0].end_time == 14.1
    assert r.evidence[0].type == "event" and r.evidence[0].track_id == 7 and r.confidence == 0.8


def test_normalize_aliases_objects_and_time_strings():
    class Hit:
        video_name, start, end, similarity, caption, modality = "vid", "00:01:05.5", 70, 0.7, "slide", "ocr"

    class Out:
        response, video_segments, citations = "ans", [Hit()], [{"modality": "asr", "time": 65.5, "content": "said x"}]

    r = normalize_rag_result(Out(), None, "p7")
    assert r.answer == "ans" and r.segments[0].video_id == "vid" and r.segments[0].start_time == 65.5
    assert r.segments[0].modalities == ["lecture_text"] and r.evidence[0].type == "transcript"


def test_normalize_strings_none_timestamps_only_and_garbage():
    assert normalize_rag_result("just text", "v", "p").answer == "just text"
    assert normalize_rag_result(None, "v", "p").empty
    r = normalize_rag_result({"answer": "a", "timestamps": [10, 25.5]}, "v", "p")
    assert [s.start_time for s in r.segments] == [10.0, 25.5]
    r = normalize_rag_result({"segments": [{"text": "no time"}, {"start": 3}]}, "v", "p")
    assert len(r.segments) == 1 and r.warnings
    assert normalize_rag_result(RAGResult(answer="x"), "v", "p").backend == "p"


def test_insufficient_flag_is_read():
    assert normalize_rag_result({"insufficient_evidence": True}, "v", "p").insufficient_evidence


# ---------------------------------------------------------------- adapter --
class P1:
    def __init__(self):
        self.last = None

    def answer(self, query, video_id=None, top_k=5, sources=None):
        self.last = dict(query=query, video_id=video_id, top_k=top_k, sources=sources)
        return {"answer": "ok", "segments": [{"start_time": 1, "end_time": 2}]}


class P2:
    def ask(self, question, video_name):
        self.last = (question, video_name)
        return "plain answer"


class P3:
    def query(self, request):
        self.last = request
        return {"answer": "from request"}


class P4:
    def answer(self, query, secret_required_arg):
        return {}


class P5:
    def answer(self, query, **kw):
        self.kw = kw
        raise ValueError("boom inside phase 7")

    def retrieve(self, query, video_id=None, top_k=3):
        self.r = (query, video_id, top_k)
        return {"segments": [{"start_time": 5, "end_time": 6}], "answer": "should be dropped"}


def req(**kw):
    return RAGRequest(query="when?", video_id="v1", top_k=4, sources=["event"], event_types=["left_turn"],
                      category="movement_analysis", **kw)


def test_adapter_maps_arguments_by_signature():
    p = P1()
    res = Phase7Adapter(p).answer(req())
    assert p.last == {"query": "when?", "video_id": "v1", "top_k": 4, "sources": ["event"]}   # unsupported args not passed
    assert res.answer == "ok" and res.segments[0].video_id == "v1" and res.backend == "phase7"


def test_adapter_handles_other_naming_styles():
    p2 = P2()
    assert Phase7Adapter(p2).answer(req()).answer == "plain answer" and p2.last == ("when?", "v1")
    p3 = P3()
    assert Phase7Adapter(p3).answer(req()).answer == "from request" and p3.last.query == "when?"


def test_adapter_rejects_unmappable_and_wraps_failures():
    with pytest.raises(BackendError):
        Phase7Adapter(P4()).answer(req())
    with pytest.raises(BackendError) as e:
        Phase7Adapter(P5()).answer(req())
    assert "boom inside phase 7" in e.value.message
    with pytest.raises(BackendUnavailableError):
        Phase7Adapter(object()).answer(req())


def test_adapter_search_uses_retrieve_and_drops_text_or_falls_back_to_answer():
    p5 = P5()
    res = Phase7Adapter(p5).search(req())
    assert res.answer is None and res.segments[0].start_time == 5 and p5.r == ("when?", "v1", 4)
    res2 = Phase7Adapter(P1()).search(req())                    # no search method: answer() reused, text dropped
    assert res2.answer is None and res2.segments and res2.warnings


def test_adapter_index_video_optional():
    class Idx:
        def __init__(self):
            self.got = None

        def index_video(self, video_id):
            self.got = video_id

    i = Idx()
    assert Phase7Adapter(i).index_video("v9") and i.got == "v9"
    assert Phase7Adapter(P1()).index_video("v9") is False


# ---------------------------------------------------------- load_backend --
def test_load_backend_mock_and_auto_fallback_and_strict_mode():
    assert load_backend(Phase7Config(backend="mock")).is_mock
    b = load_backend(Phase7Config(backend="auto", candidate_modules=["no_such_phase7_module"]))
    assert b.is_mock and b.status()["detail"]                    # explains why the mock is in use
    with pytest.raises(BackendUnavailableError):
        load_backend(Phase7Config(backend="phase7", candidate_modules=["no_such_phase7_module"]))


def test_load_backend_finds_real_pipeline_class():
    mod = types.ModuleType("fake_video_rag_mod")
    mod.VideoRAGPipeline = lambda **kw: P1()
    sys.modules["fake_video_rag_mod"] = mod
    try:
        b = load_backend(Phase7Config(backend="auto", module="fake_video_rag_mod"))
        assert isinstance(b, Phase7Adapter) and not b.is_mock
    finally:
        del sys.modules["fake_video_rag_mod"]


# ------------------------------------------------------------------- mock --
def test_mock_finds_real_stored_events_and_is_flagged(tmp_path):
    s = make_settings(tmp_path)
    write_processed_data(tmp_path, "vid1", plates=True, lecture=True, transcript=True)
    m = MockVideoRAG(s.paths)
    r = m.answer(RAGRequest(query="when did the car turn left", video_id="vid1"))
    assert r.mock and r.segments[0].start_time == 12.4 and r.evidence[0].track_id == 7
    assert "mock" in r.answer.lower() and r.warnings and not r.insufficient_evidence


def test_mock_filters_by_sources_and_event_types_and_never_invents(tmp_path):
    s = make_settings(tmp_path)
    write_processed_data(tmp_path, "vid1", plates=True, transcript=True)
    m = MockVideoRAG(s.paths)
    only_plate = m.answer(RAGRequest(query="plate MH12AB1234", video_id="vid1", sources=["plate"]))
    assert [e.type for e in only_plate.evidence] == ["plate"]
    stop = m.answer(RAGRequest(query="vehicle stopping", video_id="vid1", event_types=["left_turn"]))
    assert stop.insufficient_evidence and stop.empty                # filtered out, nothing made up
    tr = m.answer(RAGRequest(query="what is normalization", video_id="vid1", sources=["transcript"]))
    assert tr.segments[0].start_time == 325.4
    none = m.answer(RAGRequest(query="purple elephants dancing", video_id="vid1"))
    assert none.insufficient_evidence and none.confidence == 0.0


def test_mock_search_mode_has_no_answer_and_searches_all_videos(tmp_path):
    s = make_settings(tmp_path)
    write_processed_data(tmp_path, "a1")
    write_processed_data(tmp_path, "b2")
    r = MockVideoRAG(s.paths).search(RAGRequest(query="left turn", video_id=None, top_k=5))
    assert r.answer is None and {x.video_id for x in r.segments} == {"a1", "b2"}