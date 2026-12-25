"""Query classification and tool routing."""
import json

from video_agent.config import LLMConfig
from video_agent.exceptions import LLMProviderError
from video_agent.llm_providers import LLMProvider
from video_agent.query_classifier import QueryClassifier, extract_event_types
from video_agent.tools import CATEGORY_TOOLS, TOOLS, plan_for_sources, plan_tools

ALL = {"transcript", "embeddings", "tracks", "events", "plates", "lecture_text"}


def cat(q, vt="general"):
    return QueryClassifier().classify(q, vt)


def test_lecture_queries():
    for q in ["Explain database normalization", "What did the professor say about indexes?",
              "Which slide shows the ER diagram?", "Summarize the lecture", "What is a foreign key?"]:
        assert cat(q, "lecture").category == "lecture_understanding", q


def test_object_tracking_queries():
    for q in ["How many cars passed?", "Track the red truck", "Show the trajectory of track 12", "when did a person enter"]:
        assert cat(q, "cctv").category == "object_tracking", q


def test_movement_queries_and_event_types():
    c = cat("When did a car turn left?", "cctv")
    assert c.category == "movement_analysis" and c.event_types == ["left_turn"]
    assert cat("Did anyone make a right turn?").event_types == ["right_turn"]
    assert cat("any u-turns?").category == "movement_analysis"
    stops = cat("Which vehicles stopped for a long time?")
    assert stops.category == "movement_analysis" and "stopping" in stops.event_types


def test_license_plate_queries():
    assert cat("What is the license plate of the white car?", "cctv").category == "license_plate"
    assert cat("Find the number plate MH12AB1234").category == "license_plate"
    assert cat("read the registration number").category == "license_plate"


def test_general_and_vague_queries():
    c = cat("show me something interesting")
    assert c.category == "general_video_search" and c.confidence < 0.5
    assert cat("").category == "general_video_search"


def test_video_type_only_breaks_ties_never_creates_a_category():
    assert cat("show me something interesting", "lecture").category == "general_video_search"
    assert cat("show me something interesting", "cctv").category == "general_video_search"


def test_secondary_categories_for_mixed_queries():
    c = cat("When did the red car turn left and what was its plate number?", "cctv")
    assert {c.category, *c.secondary} >= {"movement_analysis", "license_plate"}


def test_extract_event_types():
    assert extract_event_types("left turn then stopped") == ["left_turn", "stopping", "stationary"]
    assert extract_event_types("hello") == []


class FakeLLM(LLMProvider):
    name = "fake-llm"

    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, 0

    @property
    def configured(self):
        return True

    def complete(self, system, user):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


def test_llm_refines_only_low_confidence_queries():
    llm = FakeLLM(json.dumps({"category": "lecture_understanding", "secondary": ["general_video_search"]}))
    c = QueryClassifier(llm, LLMConfig(classify_threshold=0.6)).classify("hmm tell me stuff", "lecture")
    assert c.method == "llm" and c.category == "lecture_understanding" and llm.calls == 1
    llm2 = FakeLLM("{}")
    QueryClassifier(llm2, LLMConfig()).classify("Explain database normalization from the slides", "lecture")
    assert llm2.calls == 0                                     # confident rules: no LLM call


def test_llm_failures_fall_back_to_rules():
    for llm in (FakeLLM("not json at all"), FakeLLM('{"category": "nonsense"}'), FakeLLM(error=LLMProviderError("down"))):
        c = QueryClassifier(llm, LLMConfig()).classify("tell me stuff", "general")
        assert c.method == "rules" and c.category == "general_video_search" and c.notes


# ------------------------------------------------------------------ tools --
def test_every_category_maps_only_to_known_tools():
    for tools in CATEGORY_TOOLS.values():
        assert all(t in TOOLS for t in tools)


def test_lecture_query_routes_to_transcript_visual_and_ocr_only():
    p = plan_tools(cat("Explain normalization", "lecture"), "lecture", ALL)
    assert p.sources == ["transcript", "visual", "lecture_text"]


def test_cctv_queries_route_to_object_event_trajectory_and_plate_tools():
    assert plan_tools(cat("When did a car turn left?", "cctv"), "cctv", ALL).sources[:3] == ["event", "trajectory", "object"]
    assert plan_tools(cat("How many cars?", "cctv"), "cctv", ALL).sources[:2] == ["object", "trajectory"]
    assert plan_tools(cat("license plate of the car", "cctv"), "cctv", ALL).sources[0] == "plate"


def test_missing_data_skips_tools_with_reason():
    p = plan_tools(cat("what is the license plate?", "cctv"), "cctv", {"tracks", "embeddings", "events"})
    assert "plate_retrieval" not in p.tools and p.tools == ["object_retrieval", "visual_retrieval"]
    assert p.skipped[0]["tool"] == "plate_retrieval" and "plate" in p.skipped[0]["reason"]


def test_disabled_tools_are_skipped():
    p = plan_tools(cat("Explain normalization", "lecture"), "lecture", ALL, {"visual_retrieval": False})
    assert "visual_retrieval" not in p.tools and {"tool": "visual_retrieval", "reason": "disabled in configuration"} in p.skipped


def test_fallback_to_whatever_exists_and_empty_plan():
    p = plan_tools(cat("what is the license plate?", "cctv"), "cctv", {"transcript"})
    assert p.tools == ["transcript_retrieval"] and p.fallback_used and p.warnings
    assert plan_tools(cat("anything", "cctv"), "cctv", set()).empty


def test_no_artifact_check_when_artifacts_is_none():
    assert len(plan_tools(cat("Explain normalization", "lecture"), "lecture", None).tools) == 3


def test_explicit_sources_plan():
    p = plan_for_sources(["plate", "transcript"], {"transcript"})
    assert p.sources == ["transcript"] and p.skipped[0]["tool"] == "plate_retrieval"