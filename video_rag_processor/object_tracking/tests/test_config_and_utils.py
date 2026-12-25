"""Offline tests: configuration validation and geometry/helpers (no model needed)."""
import unittest

import numpy as np

from object_tracking import ConfigurationError, TrackedObject, TrackingConfig
from object_tracking.utils import bbox_center, clip_bbox, draw_tracks, euclidean, resolve_device


class TestConfig(unittest.TestCase):
    def test_defaults_are_valid_and_target_people_and_vehicles(self):
        cfg = TrackingConfig()
        self.assertEqual(cfg.tracker_type, "bytetrack")
        for name in ("person", "car", "motorcycle", "bus", "truck", "bicycle"):
            self.assertIn(name, cfg.target_classes)
        self.assertEqual(cfg.effective_new_track_thresh, cfg.conf_threshold)

    def test_invalid_values_are_rejected(self):
        bad_settings = [
            dict(conf_threshold=0), dict(conf_threshold=1.5), dict(low_conf_threshold=0.9),
            dict(iou_threshold=0), dict(tracker_type="sort"), dict(device="gpu"),
            dict(frame_stride=0), dict(track_buffer_sec=0), dict(imgsz=0),
            dict(min_track_observations=0), dict(target_classes=()), dict(new_track_thresh=2),
        ]
        for kwargs in bad_settings:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ConfigurationError):
                    TrackingConfig(**kwargs)

    def test_tracker_type_is_case_insensitive_and_classes_become_tuple(self):
        cfg = TrackingConfig(tracker_type="BoTSORT", target_classes=["person", "car"])
        self.assertEqual(cfg.tracker_type, "botsort")
        self.assertEqual(cfg.target_classes, ("person", "car"))

    def test_output_layout_matches_previous_phases(self):
        cfg = TrackingConfig(output_root="processed_videos")
        self.assertEqual(cfg.output_dir_for("clip").as_posix(), "processed_videos/clip/tracking")
        self.assertEqual(cfg.csv_path_for("clip").name, "tracked_objects.csv")


class TestGeometry(unittest.TestCase):
    def test_center_clip_distance(self):
        self.assertEqual(bbox_center((10, 20, 30, 60)), (20.0, 40.0))
        self.assertEqual(clip_bbox((-5, -5, 700, 500), 640, 480), (0.0, 0.0, 640.0, 480.0))
        self.assertAlmostEqual(euclidean((0, 0), (3, 4)), 5.0)

    def test_resolve_device(self):
        import torch
        self.assertIn(resolve_device("auto"), ("cpu", "cuda:0"))
        self.assertEqual(resolve_device("cpu"), "cpu")
        if not torch.cuda.is_available():
            with self.assertRaises(ConfigurationError):   # explicit CUDA request must fail loudly
                resolve_device("cuda")

    def test_draw_tracks_changes_pixels(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        obj = TrackedObject(track_id=7, class_id=0, class_name="person", confidence=0.9, bbox=(20, 40, 120, 180))
        draw_tracks(frame, [obj], "00:00:01")
        self.assertGreater(int(frame.sum()), 0)


if __name__ == "__main__":
    unittest.main()