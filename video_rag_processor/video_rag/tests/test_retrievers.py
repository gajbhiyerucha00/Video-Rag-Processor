"""Multimodal retrieval and relevance ranking, per source, each in its own embedding space."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from video_rag import (JsonMapping, JsonTimelineRetriever, Modality as M, PayloadMapping, PayloadRetriever,
                       RetrievalError, TrackingRetriever, VisualRetriever, calibrate)
from video_rag.tests.helpers import DIM, FRAMES, build_project, hash_embed


def write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding="utf-8")
    return path


class TestCalibration(unittest.TestCase):
    def test_maps_raw_scores_onto_0_1(self):
        self.assertEqual(calibrate(0.18, 0.18, 0.32), 0.0)
        self.assertEqual(calibrate(0.40, 0.18, 0.32), 1.0)
        self.assertAlmostEqual(calibrate(0.25, 0.18, 0.32), 0.5)
        self.assertEqual(calibrate(0.0, 0.18, 0.32), 0.0)
        with self.assertRaises(ValueError):
            calibrate(0.5, 0.3, 0.3)


class TestVisualRetriever(unittest.TestCase):
    def setUp(self):
        self.project = build_project(Path(tempfile.mkdtemp()))
        self.retriever = VisualRetriever(self.project.searcher, hash_embed)

    def test_ranks_matching_frames_first_with_exact_timestamps_and_frame_refs(self):
        found = self.retriever.retrieve("database normalization", ["lecture01"], 6)
        top = sorted(found, key=lambda e: -e.relevance)[:2]
        self.assertEqual(sorted(e.start_sec for e in top), [10.0, 12.0])
        for e in found:
            self.assertEqual((e.modality, e.video_id, e.start_sec, e.end_sec), (M.VISUAL, "lecture01", e.start_sec, e.start_sec))
            self.assertEqual(e.frame_filename, f"frame_{int(e.start_sec):07d}.jpg")
            self.assertEqual(e.frame_index, int(e.start_sec) * 30)
            self.assertTrue(0.0 <= e.relevance <= 1.0)

    def test_unrelated_query_gets_zero_relevance(self):
        found = self.retriever.retrieve("recipe for chocolate cake", None, 6)
        self.assertTrue(all(e.relevance == 0.0 for e in found))

    def test_video_filter(self):
        self.assertEqual(self.retriever.retrieve("database", ["nope"], 5), [])


class TestJsonTimelineRetriever(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.tmpl = f"{self.root.as_posix()}/{{video_id}}/t.json"

    def test_transcript_keyword_ranking(self):
        write(self.root / "lec" / "t.json", {"segments": [
            {"start": 9, "end": 13, "text": "Today we discuss database normalization"},
            {"start": 58, "end": 63, "text": "A join combines rows from two tables"},
            {"start": 90, "end": 95, "text": "Normalization removes redundancy in a database"}]})
        r = JsonTimelineRetriever(M.TRANSCRIPT, self.tmpl)
        found = r.retrieve("what is database normalization", None, 5)
        self.assertEqual([e.start_sec for e in found], [9.0, 90.0])      # both mention it; the join segment doesn't
        self.assertEqual((found[0].start_sec, found[0].end_sec), (9.0, 13.0))
        self.assertEqual(r.retrieve("chocolate cake recipe", None, 5), [])
        self.assertEqual(r.available_videos(), ["lec"])

    def test_partial_matches_score_lower_than_full_matches(self):
        write(self.root / "lec" / "t.json", {"segments": [
            {"start": 1, "end": 2, "text": "database normalization explained"},
            {"start": 5, "end": 6, "text": "database backups"}]})
        found = {e.start_sec: e.relevance for e in JsonTimelineRetriever(M.TRANSCRIPT, self.tmpl).retrieve(
            "database normalization", ["lec"], 5)}
        self.assertEqual(found[1.0], 1.0)
        self.assertTrue(0 < found[5.0] < 1.0)

    def test_ocr_single_timestamp_items_and_milliseconds(self):
        write(self.root / "lec" / "t.json", {"items": [{"time_ms": 11000, "text": "1NF 2NF 3NF"}]})
        r = JsonTimelineRetriever(M.OCR, self.tmpl, JsonMapping(items_key="items", end_key=None,
                                                                 time_key="time_ms", unit="ms"))
        (e,) = r.retrieve("which normal forms 1NF", None, 3)
        self.assertEqual((e.start_sec, e.end_sec, e.text), (11.0, 11.0, "1NF 2NF 3NF"))

    def test_event_labels_are_searchable(self):
        write(self.root / "cam" / "t.json", [
            {"type": "left_turn", "object": "car", "start_time": "00:00:31", "end_time": "00:00:35", "track_id": 4},
            {"type": "right_turn", "object": "truck", "start_time": "00:01:10", "end_time": "00:01:14", "track_id": 9}])
        r = JsonTimelineRetriever(M.EVENT, self.tmpl, JsonMapping(
            items_key=None, start_key="start_time", end_key="end_time", text_keys=("object",),
            label_key="type", extra_keys=("track_id",)))
        found = r.retrieve("car turning left", None, 5)
        self.assertEqual((found[0].start_sec, found[0].end_sec), (31.0, 35.0))
        self.assertEqual(found[0].metadata["track_id"], 4)
        self.assertEqual(found[0].metadata["label"], "left turn")
        self.assertGreater(found[0].relevance, max([e.relevance for e in found[1:]] or [0]))

    def test_items_with_bad_timestamps_are_skipped_not_fatal(self):
        write(self.root / "lec" / "t.json", {"segments": [
            {"start": "garbage", "end": 2, "text": "database"}, {"start": 3, "end": 4, "text": "database normalization"}]})
        found = JsonTimelineRetriever(M.TRANSCRIPT, self.tmpl).retrieve("database", None, 5)
        self.assertEqual([e.start_sec for e in found], [3.0])

    def test_unreadable_files_raise_retrieval_error(self):
        write(self.root / "bad" / "t.json", "{not json")
        write(self.root / "wrong" / "t.json", {"segments": "oops"})
        for vid in ("bad", "wrong"):
            with self.subTest(vid=vid), self.assertRaises(RetrievalError):
                JsonTimelineRetriever(M.TRANSCRIPT, self.tmpl).retrieve("database", [vid], 5)

    def test_missing_file_means_no_evidence(self):
        self.assertEqual(JsonTimelineRetriever(M.TRANSCRIPT, self.tmpl).retrieve("database", ["ghost"], 5), [])


class TestPayloadRetriever(unittest.TestCase):
    """Semantic search over a SEPARATE Qdrant collection of text embeddings (transcript segments)."""

    def setUp(self):
        self.client = QdrantClient(":memory:")
        self.client.create_collection("transcript_text", vectors_config=qm.VectorParams(size=DIM, distance=qm.Distance.COSINE))
        rows = [("a", 9, 13, "Today we discuss database normalization"), ("a", 58, 63, "A join combines rows from tables"),
                ("b", 5, 9, "Database normalization again in another video")]
        self.client.upsert("transcript_text", [
            qm.PointStruct(id=i, vector=hash_embed(text).tolist(),
                           payload={"video_name": v, "start_sec": s, "end_sec": e, "text": text})
            for i, (v, s, e, text) in enumerate(rows)])
        self.retriever = PayloadRetriever(M.TRANSCRIPT, self.client, "transcript_text", hash_embed, floor=0.2, ceil=0.6)

    def test_ranking_and_timestamps(self):
        found = self.retriever.retrieve("database normalization", None, 3)
        self.assertEqual(found[0].relevance, 1.0)
        self.assertEqual({(e.video_id, e.start_sec, e.end_sec) for e in found[:2]}, {("a", 9.0, 13.0), ("b", 5.0, 9.0)})
        self.assertLess(found[-1].relevance, 0.1)                       # the unrelated "join" segment

    def test_video_filter_and_custom_payload_keys(self):
        self.assertEqual({e.video_id for e in self.retriever.retrieve("database", ["b"], 5)}, {"b"})
        self.client.create_collection("other", vectors_config=qm.VectorParams(size=DIM, distance=qm.Distance.COSINE))
        self.client.upsert("other", [qm.PointStruct(id=1, vector=hash_embed("left turn car").tolist(),
                                                    payload={"video_id": "cam", "t": "00:00:31", "caption": "left turn car"})])
        mapping = PayloadMapping(video_key="video_id", start_key=None, end_key=None, time_key="t", text_key="caption")
        (e,) = PayloadRetriever(M.EVENT, self.client, "other", hash_embed, mapping).retrieve("car turning left", None, 3)
        self.assertEqual((e.video_id, e.start_sec, e.text), ("cam", 31.0, "left turn car"))

    def test_missing_collection_raises_retrieval_error(self):
        with self.assertRaises(RetrievalError):
            PayloadRetriever(M.TRANSCRIPT, self.client, "does_not_exist", hash_embed).retrieve("x y", None, 3)

    def test_embedding_spaces_stay_separate_collections(self):
        project = build_project(Path(tempfile.mkdtemp()))
        frame_collection = project.store.client.get_collections().collections[0].name
        self.assertNotEqual(frame_collection, "transcript_text")        # frames and transcript never share a collection


class TestTrackingRetriever(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        write(self.root / "cam" / "tracking" / "tracking_summary.json", {"tracks": [
            {"track_id": 4, "class_name": "car", "first_timestamp_sec": 30.0, "last_timestamp_sec": 41.0,
             "num_observations": 100, "num_gaps": 1, "start_center": [1, 2], "end_center": [3, 4], "path_length_px": 500},
            {"track_id": 5, "class_name": "car", "first_timestamp_sec": 50.0, "last_timestamp_sec": 51.0, "num_observations": 8},
            {"track_id": 6, "class_name": "person", "first_timestamp_sec": 20.0, "last_timestamp_sec": 25.0, "num_observations": 40}]})
        self.r = TrackingRetriever(f"{self.root.as_posix()}/{{video_id}}/tracking/tracking_summary.json")

    def test_class_in_question_selects_tracks_and_longer_tracks_rank_higher(self):
        found = self.r.retrieve("when does a car appear", None, 5)
        self.assertEqual([e.metadata["track_id"] for e in found], [4, 5])
        self.assertEqual((found[0].start_sec, found[0].end_sec, found[0].text), (30.0, 41.0, "car #4"))
        self.assertGreater(found[0].relevance, found[1].relevance)

    def test_synonyms_and_no_object_words(self):
        self.assertEqual({e.metadata["class_name"] for e in self.r.retrieve("any pedestrians?", None, 5)}, {"person"})
        self.assertEqual(len(self.r.retrieve("show the vehicles", None, 5)), 2)
        self.assertEqual(self.r.retrieve("what is on the slide", None, 5), [])


class TestRealPhase4Output(unittest.TestCase):
    """The retriever reading the tracking summary written by the real Phase 4 pipeline (real YOLO11)."""

    def test_reads_phase4_output(self):
        try:
            from object_tracking import ModelLoadError, ObjectTrackingPipeline, TrackingConfig, YOLODetector
            from object_tracking.tests.helpers import make_sliding_video
            detector = YOLODetector(TrackingConfig(device="cpu", log_level="WARNING"))
            tmp = Path(tempfile.mkdtemp())
            video = make_sliding_video(tmp / "slide.mp4", n_frames=20, fps=10)
        except (ImportError, ModelLoadError, unittest.SkipTest) as exc:
            self.skipTest(f"YOLO11 / test photo unavailable: {exc}")
        cfg = TrackingConfig(device="cpu", output_root=str(tmp / "pv"), log_level="WARNING")
        result = ObjectTrackingPipeline(cfg, detector=detector).process(str(video))
        found = TrackingRetriever(f"{(tmp / 'pv').as_posix()}/{{video_id}}/tracking/tracking_summary.json") \
            .retrieve("where is the bus", None, 5)
        bus = [t for t in result["tracks"] if t["class_name"] == "bus"]
        self.assertEqual(len(found), len(bus))
        self.assertEqual((found[0].video_id, found[0].start_sec, found[0].end_sec),
                         ("slide", bus[0]["first_timestamp_sec"], bus[0]["last_timestamp_sec"]))


if __name__ == "__main__":
    unittest.main()