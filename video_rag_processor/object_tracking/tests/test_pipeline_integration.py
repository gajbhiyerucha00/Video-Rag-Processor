"""
Integration tests with REAL YOLO11 inference and a REAL tracker (ByteTrack / BoT-SORT).

Test videos are made from the real bus/people photo bundled with Ultralytics, moved at a known
speed, so results are checked against ground truth. The first run downloads yolo11n.pt (~5 MB);
if the weights cannot be obtained (offline) these tests are skipped.
"""
import contextlib
import csv
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from object_tracking import (
    ConfigurationError, InvalidFrameError, InvalidVideoInputError, ModelLoadError,
    ObjectTrackingPipeline, TrackingConfig, YOLODetector,
)
from object_tracking.cli import main as cli_main
from object_tracking.tests.helpers import make_blank_video, make_sliding_video, real_photo

STEP_PX, FPS, N_FRAMES = 3, 10, 30


def _slope(trajectory, axis):
    frames = np.array([p.frame_index for p in trajectory.points], dtype=float)
    values = np.array([p.center[axis] for p in trajectory.points], dtype=float)
    return float(np.polyfit(frames, values, 1)[0])


class RealModelTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        try:
            cls.detector = YOLODetector(TrackingConfig(device="cpu", log_level="WARNING"))
        except (ModelLoadError, ImportError) as exc:
            raise unittest.SkipTest(f"YOLO11 weights/ultralytics unavailable: {exc}")
        cls.slide = make_sliding_video(cls.tmp / "slide.mp4", n_frames=N_FRAMES, fps=FPS, step=STEP_PX)

    def run_pipeline(self, video, **overrides):
        settings = dict(device="cpu", output_root=str(self.tmp / "out"), log_level="WARNING")
        settings.update(overrides)
        return ObjectTrackingPipeline(TrackingConfig(**settings), detector=self.detector).process(str(video))

    @staticmethod
    def long_tracks(result, class_name, min_fraction=0.9, total=N_FRAMES):
        return [t for t in result["trajectories"]
                if t.class_name == class_name and len(t.points) >= min_fraction * total]


class TestDetection(RealModelTestCase):
    def test_detects_people_and_vehicles_with_valid_boxes(self):
        frame = real_photo()
        h, w = frame.shape[:2]
        detections = self.detector.detect(frame)
        names = {d.class_name for d in detections}
        self.assertIn("person", names)
        self.assertIn("bus", names)                       # a vehicle class
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            self.assertTrue(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h, d.bbox)
            self.assertTrue(0.0 < d.confidence <= 1.0)
            self.assertIn(d.class_name, TrackingConfig().target_classes)
            self.assertEqual(self.detector.names[d.class_id], d.class_name)

    def test_empty_frame_gives_no_detections(self):
        self.assertEqual(self.detector.detect(np.zeros((480, 640, 3), dtype=np.uint8)), [])

    def test_invalid_frames_raise_cleanly(self):
        for bad in (None, np.zeros((0, 0, 3), dtype=np.uint8), np.zeros((10, 10), dtype=np.uint8), "frame"):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(InvalidFrameError):
                    self.detector.detect(bad)

    def test_unknown_class_name_is_a_configuration_error(self):
        with self.assertRaises(ConfigurationError):
            YOLODetector(TrackingConfig(device="cpu", target_classes=("unicorn",), log_level="WARNING"))

    def test_class_filter_is_respected(self):
        only_buses = YOLODetector(TrackingConfig(device="cpu", target_classes=("bus",), log_level="WARNING"))
        found = only_buses.detect(real_photo())
        self.assertTrue(found)
        self.assertEqual({d.class_name for d in found}, {"bus"})


class TestTracking(RealModelTestCase):
    def test_ids_stay_consistent_across_frames(self):
        result = self.run_pipeline(self.slide)
        buses = self.long_tracks(result, "bus")
        people = self.long_tracks(result, "person")
        self.assertEqual(len([t for t in result["trajectories"] if t.class_name == "bus"]), 1)  # no ID switches
        self.assertEqual(len(buses), 1)
        self.assertGreaterEqual(len(people), 3)
        for t in buses + people:                           # followed on (almost) every frame, one ID
            self.assertEqual(t.gaps(), [])
        self.assertEqual(len({t.track_id for t in buses + people}), len(buses + people))  # unique IDs

    def test_trajectory_matches_known_motion_and_timestamps(self):
        result = self.run_pipeline(self.slide)
        tracks = self.long_tracks(result, "bus") + self.long_tracks(result, "person")
        self.assertGreaterEqual(len(tracks), 4)
        for t in tracks:
            self.assertAlmostEqual(_slope(t, 0), STEP_PX, delta=0.4)      # moves +3 px/frame in x
            self.assertAlmostEqual(_slope(t, 1), 0.0, delta=0.5)          # no vertical motion
            for p in t.points:                                            # timestamps = frame / fps
                self.assertAlmostEqual(p.timestamp_sec, p.frame_index / FPS, places=6)
                x1, y1, x2, y2 = p.bbox
                self.assertEqual(p.center, ((x1 + x2) / 2, (y1 + y2) / 2))

    def test_track_survives_temporary_disappearance(self):
        gone = range(12, 18)                                              # 6 frames completely empty
        video = make_sliding_video(self.tmp / "vanish.mp4", n_frames=N_FRAMES, fps=FPS, step=STEP_PX,
                                   blank_frames=gone)
        result = self.run_pipeline(video)
        buses = [t for t in result["trajectories"] if t.class_name == "bus"]
        self.assertEqual(len(buses), 1)                                   # same ID before and after
        gaps = buses[0].gaps()
        self.assertEqual(len(gaps), 1)
        self.assertEqual((gaps[0]["last_seen_frame"], gaps[0]["reappeared_frame"], gaps[0]["lost_frames"]),
                         (11, 18, 6))
        self.assertEqual(len(buses[0].points), N_FRAMES - len(gone))

    def test_botsort_tracks_too(self):
        result = self.run_pipeline(self.slide, tracker_type="botsort")
        buses = self.long_tracks(result, "bus")
        self.assertEqual(len(buses), 1)
        self.assertAlmostEqual(_slope(buses[0], 0), STEP_PX, delta=0.4)

    def test_frame_stride_keeps_true_frame_numbers(self):
        result = self.run_pipeline(self.slide, frame_stride=2)
        s = result["summary"]
        self.assertEqual(s["frames_processed"], math.ceil(N_FRAMES / 2))
        self.assertEqual(s["frames_skipped_by_stride"], N_FRAMES // 2)
        buses = self.long_tracks(result, "bus", total=N_FRAMES // 2)
        self.assertEqual(len(buses), 1)
        self.assertTrue(all(p.frame_index % 2 == 0 for p in buses[0].points))
        self.assertEqual(buses[0].gaps(), [])                             # stride-aware gap math
        self.assertAlmostEqual(_slope(buses[0], 0), STEP_PX, delta=0.4)   # still px per ORIGINAL frame


class TestOutputs(RealModelTestCase):
    def test_json_and_csv_are_saved_per_video(self):
        result = self.run_pipeline(self.slide, save_annotated_video=True)
        files = {k: Path(v) for k, v in result["output_files"].items()}
        self.assertEqual(files["summary"].parent.as_posix().split("/")[-2:], ["slide", "tracking"])
        for path in files.values():
            self.assertTrue(path.exists() and path.stat().st_size > 0, path)
        self.assertEqual(list(files["summary"].parent.glob("*.tmp")), [])  # atomic writes leave no temp files

        summary = json.loads(files["summary"].read_text())
        self.assertEqual(summary["video_metadata"]["fps"], FPS)
        self.assertEqual(summary["video_metadata"]["total_frames"], N_FRAMES)
        self.assertEqual(summary["processing_config"]["tracker_type"], "bytetrack")
        self.assertEqual(summary["processing_config"]["resolved_device"], "cpu")
        self.assertIsNotNone(summary["model_info"]["libraries"]["ultralytics"])
        self.assertEqual(summary["summary"]["num_tracks"], len(summary["tracks"]))
        self.assertNotIn("trajectory", summary["tracks"][0])               # summary file has no point lists

        trajectories = json.loads(files["trajectories"].read_text())
        self.assertEqual(len(trajectories["tracks"]), summary["summary"]["num_tracks"])
        first = trajectories["tracks"][0]["trajectory"][0]
        for key in ("frame_index", "timestamp_sec", "timestamp", "bbox", "center", "confidence",
                    "class_id", "class_name"):
            self.assertIn(key, first)

        with open(files["csv"], newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        expected = sum(len(t["trajectory"]) for t in trajectories["tracks"])
        self.assertEqual(len(rows), expected)
        self.assertGreaterEqual(summary["summary"]["total_observations"], expected)
        order = [(int(r["frame_index"]), int(r["track_id"])) for r in rows]
        self.assertEqual(order, sorted(order))
        r = rows[0]
        self.assertAlmostEqual(float(r["cx"]), (float(r["x1"]) + float(r["x2"])) / 2, delta=0.11)

        cap = cv2.VideoCapture(str(files["annotated_video"]))
        self.assertTrue(cap.isOpened())
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), N_FRAMES)
        cap.release()

    def test_min_track_length_filters_output(self):
        full = self.run_pipeline(self.slide)
        filtered = self.run_pipeline(self.slide, min_track_observations=N_FRAMES - 2)
        self.assertLessEqual(filtered["summary"]["num_tracks"], full["summary"]["num_tracks"])
        self.assertTrue(all(len(t.points) >= N_FRAMES - 2 for t in filtered["trajectories"]))
        self.assertEqual(filtered["summary"]["num_tracks_before_filtering"], full["summary"]["num_tracks_before_filtering"])


class TestEdgeCases(RealModelTestCase):
    def test_video_without_detections_produces_empty_but_valid_results(self):
        video = make_blank_video(self.tmp / "blank.mp4", n_frames=15, fps=FPS)
        result = self.run_pipeline(video)
        s = result["summary"]
        self.assertEqual((s["num_tracks"], s["total_observations"]), (0, 0))
        self.assertEqual(s["frames_processed"], 15)
        self.assertEqual(s["frames_without_detections"], 15)
        self.assertEqual(result["tracks"], [])
        files = result["output_files"]
        self.assertEqual(json.loads(Path(files["trajectories"]).read_text())["tracks"], [])
        with open(files["csv"], newline="", encoding="utf-8") as f:
            self.assertEqual(len(list(csv.reader(f))), 1)                  # header only

    def test_invalid_inputs_raise_invalid_video_error(self):
        not_a_video = self.tmp / "fake.mp4"
        not_a_video.write_text("this is not a video")
        empty = self.tmp / "empty.mp4"
        empty.write_bytes(b"")
        for bad in (self.tmp / "missing.mp4", not_a_video, empty, self.tmp):
            with self.subTest(path=bad.name):
                with self.assertRaises(InvalidVideoInputError):
                    self.run_pipeline(bad)

    def test_cli_success_and_failure_exit_codes(self):
        out = self.tmp / "cli_out"
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            code = cli_main(["--video", str(self.slide), "--device", "cpu", "--output-root", str(out),
                             "--log-level", "ERROR"])
        self.assertEqual(code, 0)
        self.assertIn("Tracks:", stdout.getvalue())
        self.assertTrue((out / "slide" / "tracking" / "trajectories.json").exists())
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            code = cli_main(["--video", str(self.tmp / "nope.mp4"), "--device", "cpu", "--output-root", str(out),
                             "--log-level", "ERROR"])
        self.assertEqual(code, 1)
        self.assertIn("ERROR", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()