"""End-to-end Video-RAG: lecture and CCTV queries, missing evidence, failures, alignment, CLI."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from video_rag import (EvidenceRetriever, JsonMapping, JsonTimelineRetriever, LLMError, Modality as M, RAGConfig,
                       RetrievalError, TrackingRetriever, VideoRAGPipeline)
from video_rag.cli import main as cli_main
from video_rag.tests.helpers import ScriptedLLM, build_project, make_pipeline


class TestLectureQueries(unittest.TestCase):
    def setUp(self):
        self.project = build_project(Path(tempfile.mkdtemp()))

    def test_segments_merge_visual_transcript_and_ocr_with_exact_timestamps(self):
        search = make_pipeline(self.project).find_segments("what is database normalization?", "lecture01")
        (seg,) = search.segments                                   # the "join" part of the lecture is not relevant
        self.assertEqual((seg.segment_id, seg.video_id), ("S1", "lecture01"))
        self.assertEqual((seg.start_sec, seg.end_sec), (8.0, 16.0))       # frames 10-14 +/-2s, speech 9-13, OCR at 11
        self.assertEqual(seg.modalities, ["ocr", "transcript", "visual"])
        self.assertGreater(seg.score, 0.9)
        self.assertEqual([(f.timestamp_sec, f.frame_index, f.frame_filename) for f in seg.frames],
                         [(10.0, 300, "frame_0000010.jpg"), (12.0, 360, "frame_0000012.jpg"),
                          (14.0, 420, "frame_0000014.jpg")])
        self.assertEqual(seg.text_of(M.TRANSCRIPT), "Today we discuss database normalization")
        self.assertEqual(seg.text_of(M.OCR), "Normalization: 1NF 2NF 3NF")

    def test_a_different_question_finds_a_different_moment(self):
        (seg,) = make_pipeline(self.project).find_segments("how does a join work", "lecture01").segments
        self.assertEqual((seg.start_sec, seg.end_sec), (57.5, 64.0))
        self.assertEqual(seg.modalities, ["ocr", "transcript", "visual"])

    def test_answer_is_grounded_with_valid_timestamps_and_only_relevant_evidence_is_sent(self):
        llm = ScriptedLLM("Database normalization is introduced and the slide lists 1NF, 2NF and 3NF [S1 00:00:11].")
        answer = make_pipeline(self.project, llm).answer("what is database normalization?", "lecture01")
        self.assertTrue(answer.sufficient_evidence and answer.grounded)
        self.assertEqual([(c.segment_id, c.start_sec, c.valid) for c in answer.citations], [("S1", 11.0, True)])
        self.assertEqual(answer.warnings, [])
        request = llm.requests[0]
        self.assertIn('<segment id="S1" video="lecture01" start="00:00:08" end="00:00:16"', request.user_text)
        self.assertIn("[00:00:09-00:00:13] Today we discuss database normalization", request.user_text)
        self.assertNotIn("Thanks for watching", request.user_text)        # not the whole video
        self.assertNotIn("JOIN", request.user_text)
        self.assertEqual(len(request.images), 3)                          # only this segment's frames
        self.assertEqual(answer.llm["images_sent"], 3)
        json.dumps(answer.to_dict())                                      # fully serialisable

    def test_invented_timestamp_in_the_answer_is_caught(self):
        llm = ScriptedLLM("It is covered near the end [S1 00:01:40].")
        answer = make_pipeline(self.project, llm).answer("what is database normalization?")
        self.assertFalse(answer.grounded)
        self.assertTrue(any("do not match" in w for w in answer.warnings))

    def test_no_relevant_evidence_means_no_model_call(self):
        llm = ScriptedLLM("should never be used")
        answer = make_pipeline(self.project, llm).answer("recipe for chocolate cake", "lecture01")
        self.assertFalse(answer.sufficient_evidence)
        self.assertEqual((answer.segments, llm.requests), ([], []))
        self.assertIn("could not find enough evidence", answer.answer)

    def test_model_may_decline_when_weak_evidence_does_not_answer(self):
        llm = ScriptedLLM("INSUFFICIENT_EVIDENCE: only a goodbye frame was found [S1 00:01:40].")
        answer = make_pipeline(self.project, llm).answer("what did the speaker eat for lunch?", "lecture01")
        self.assertEqual(len(llm.requests), 1)
        self.assertFalse(answer.sufficient_evidence)
        self.assertNotIn("INSUFFICIENT_EVIDENCE", answer.answer)

    def test_model_outage_still_returns_timestamped_evidence(self):
        answer = make_pipeline(self.project, ScriptedLLM(LLMError("HTTP 500"))).answer("what is database normalization?")
        self.assertIn("[S1 00:00:", answer.answer)
        self.assertTrue(any("model request failed" in w for w in answer.warnings))
        self.assertEqual(answer.llm["provider"], "extractive")

    def test_without_a_configured_model_the_answer_is_extractive(self):
        answer = make_pipeline(self.project).answer("how does a join work")
        self.assertIn("A join combines rows from two tables", answer.answer)
        self.assertTrue(all(c.valid for c in answer.citations) and answer.citations)

    def test_video_filter_by_id_and_list(self):
        pipe = make_pipeline(self.project)
        self.assertEqual(pipe.find_segments("database normalization", ["lecture01"]).segments[0].video_id, "lecture01")
        self.assertEqual(pipe.find_segments("database normalization", "other_video").segments, [])

    def test_transcript_offset_aligns_audio_to_the_video_clock(self):
        cfg = RAGConfig.from_dict({"processed_videos_root": self.project.root.as_posix(),
                                   "modalities": {"transcript": {"offset_sec": 2.0}}})
        pipe = VideoRAGPipeline(cfg, make_pipeline(self.project).retrievers)
        (seg,) = pipe.find_segments("database normalization", "lecture01").segments
        speech = seg.items(M.TRANSCRIPT)[0]
        self.assertEqual((speech.start_sec, speech.end_sec), (11.0, 15.0))
        self.assertEqual((speech.metadata["original_start_sec"], speech.metadata["original_end_sec"]), (9.0, 13.0))

    def test_strict_routing_skips_unrelated_sources(self):
        cfg_pipe = make_pipeline(self.project, routing_mode="strict")
        search = cfg_pipe.find_segments("what did the professor say about normalization", "lecture01")
        self.assertEqual({m.value for m in search.routing.modalities}, {"transcript", "visual"})
        self.assertNotIn("ocr", search.segments[0].modalities)

    def test_input_validation(self):
        pipe = make_pipeline(self.project)
        for bad in ("", "   ", None):
            with self.assertRaises(ValueError):
                pipe.find_segments(bad)
        with self.assertRaises(ValueError):
            pipe.find_segments("x y", [])
        with self.assertRaises(RetrievalError):
            VideoRAGPipeline(RAGConfig(), []).find_segments("anything")


class BrokenRetriever(EvidenceRetriever):
    modality, name = M.EVENT, "broken-events"

    def retrieve(self, query, video_ids, top_k):
        raise RetrievalError("event index unavailable")


class TestFailureIsolation(unittest.TestCase):
    def setUp(self):
        self.project = build_project(Path(tempfile.mkdtemp()))

    def test_one_failing_source_does_not_block_the_others(self):
        pipe = make_pipeline(self.project)
        pipe.retrievers.append(BrokenRetriever())
        search = pipe.find_segments("what is database normalization?")
        self.assertEqual(len(search.segments), 1)
        self.assertTrue(any("event index unavailable" in w for w in search.warnings))

    def test_all_sources_failing_is_an_error(self):
        with self.assertRaises(RetrievalError):
            VideoRAGPipeline(RAGConfig(), [BrokenRetriever()]).find_segments("car turning left")


class TestCctvQueries(unittest.TestCase):
    """Event + object evidence only (no transcript/visual), as for traffic-camera footage."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        cam = self.root / "cam01"
        (cam / "events").mkdir(parents=True)
        (cam / "tracking").mkdir()
        (cam / "events" / "events.json").write_text(json.dumps({"events": [
            {"type": "left_turn", "object": "car", "start_time": 31.2, "end_time": 34.8, "track_id": 4},
            {"type": "right_turn", "object": "truck", "start_time": 70.0, "end_time": 74.0, "track_id": 9}]}))
        (cam / "tracking" / "tracking_summary.json").write_text(json.dumps({"tracks": [
            {"track_id": 4, "class_name": "car", "first_timestamp_sec": 30.0, "last_timestamp_sec": 41.0, "num_observations": 100},
            {"track_id": 9, "class_name": "truck", "first_timestamp_sec": 69.0, "last_timestamp_sec": 75.0, "num_observations": 60}]}))
        r = self.root.as_posix()
        self.retrievers = [
            JsonTimelineRetriever(M.EVENT, f"{r}/{{video_id}}/events/events.json", JsonMapping(
                items_key="events", start_key="start_time", end_key="end_time", text_keys=("object",),
                label_key="type", extra_keys=("track_id",))),
            TrackingRetriever(f"{r}/{{video_id}}/tracking/tracking_summary.json")]

    def test_event_and_tracked_object_merge_into_one_segment(self):
        pipe = VideoRAGPipeline(RAGConfig(processed_videos_root=self.root.as_posix()), self.retrievers)
        search = pipe.find_segments("show the car turning left", "cam01")
        (seg,) = search.segments                                   # the truck's right turn is not relevant
        self.assertEqual((seg.start_sec, seg.end_sec), (29.2, 41.0))
        self.assertEqual(seg.modalities, ["event", "object"])
        self.assertEqual({m.value for m in search.routing.matched}, {"event", "object"})
        event = seg.items(M.EVENT)[0]
        self.assertEqual((event.start_sec, event.end_sec, event.metadata["track_id"]), (31.2, 34.8, 4))

    def test_grounded_answer_cites_the_event_time(self):
        llm = ScriptedLLM("A car makes a left turn [S1 00:00:31-00:00:34].")
        pipe = VideoRAGPipeline(RAGConfig(processed_videos_root=self.root.as_posix()), self.retrievers, llm=llm)
        answer = pipe.answer("when does the car turn left?", "cam01")
        self.assertTrue(answer.grounded)
        self.assertIn("Events:", llm.requests[0].user_text)
        self.assertIn("Tracked objects:", llm.requests[0].user_text)
        self.assertEqual(llm.requests[0].images, [])                # no frames for this video: text-only evidence


class TestCli(unittest.TestCase):
    def setUp(self):
        self.project = build_project(Path(tempfile.mkdtemp()))
        self.base = ["--root", self.project.root.as_posix(), "--no-visual"]

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli_main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_segments_only_json(self):
        code, out, _ = self.run_cli(*self.base, "--query", "what is database normalization", "--segments-only", "--json")
        self.assertEqual(code, 0)
        (seg,) = json.loads(out)["segments"]
        # Default config has only the transcript source and --no-visual skips frames: speech 9-13 +/-0.5s.
        self.assertEqual((seg["start_sec"], seg["end_sec"], seg["modalities"]), (8.5, 13.5, ["transcript"]))
        self.assertEqual((seg["start_timestamp"], seg["end_timestamp"]), ("00:00:08", "00:00:13"))

    def test_sources_come_from_a_json_config_file(self):
        config = Path(tempfile.mkdtemp()) / "rag.json"
        config.write_text(json.dumps({"sources": [
            {"modality": "transcript", "path_template": "{root}/{video_id}/transcript/transcript.json"},
            {"modality": "ocr", "path_template": "{root}/{video_id}/ocr/ocr.json", "items_key": "items",
             "end_key": None, "time_key": "timestamp_sec"}]}))
        code, out, _ = self.run_cli(*self.base, "--config", str(config), "--segments-only", "--json",
                                    "--query", "what is database normalization")
        self.assertEqual(code, 0)
        (seg,) = json.loads(out)["segments"]
        self.assertEqual((seg["start_sec"], seg["end_sec"], seg["modalities"]), (8.5, 14.0, ["ocr", "transcript"]))

    def test_extractive_answer_and_saved_output(self):
        target = Path(tempfile.mkdtemp()) / "result.json"
        code, out, _ = self.run_cli(*self.base, "--query", "how does a join work", "--output", str(target))
        self.assertEqual(code, 0)
        self.assertIn("A join combines rows", out)
        self.assertIn("=== 1 segment(s) ===", out)
        self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["segments"][0]["video_id"], "lecture01")

    def test_list_sources_and_errors(self):
        code, out, _ = self.run_cli(*self.base, "--list-sources")
        self.assertEqual(code, 0)
        self.assertIn("lecture01", out)
        self.assertEqual(self.run_cli(*self.base)[0], 2)                                   # no query
        code, _, err = self.run_cli(*self.base, "--query", "x y", "--config", "missing.json")
        self.assertEqual(code, 1)
        self.assertIn("ERROR", err)
        code, _, err = self.run_cli(*self.base, "--query", "x y", "--llm-provider", "anthropic", "--llm-model", "m",
                                    "--llm-key-env", "NO_SUCH_VAR_123")
        self.assertEqual(code, 1)
        self.assertIn("API key", err)


if __name__ == "__main__":
    unittest.main()