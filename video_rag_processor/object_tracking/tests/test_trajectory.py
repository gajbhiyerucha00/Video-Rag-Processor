"""Offline tests of trajectory storage (pure data logic: no model needed)."""
import json
import unittest

from object_tracking import TrackedObject, TrajectoryManager


def obj(track_id, bbox, cls_name="car", cls_id=2, conf=0.9):
    return TrackedObject(track_id=track_id, class_id=cls_id, class_name=cls_name, confidence=conf, bbox=bbox)


class TestTrajectoryManager(unittest.TestCase):
    def test_stores_bbox_center_confidence_and_timestamps(self):
        m = TrajectoryManager()
        m.update(0, 0.0, [obj(1, (10, 20, 50, 100), conf=0.8)])
        m.update(1, 0.04, [obj(1, (14, 20, 54, 100), conf=0.9)])
        (t,) = m.get_trajectories()
        p0, p1 = t.points
        self.assertEqual(p0.bbox, (10.0, 20.0, 50.0, 100.0))
        self.assertEqual(p0.center, (30.0, 60.0))
        self.assertEqual(p1.center, (34.0, 60.0))
        self.assertEqual((p0.frame_index, p1.frame_index), (0, 1))
        d = p1.to_dict()
        self.assertEqual(d["timestamp"], "00:00:00")
        self.assertEqual(d["center"], [34.0, 60.0])
        self.assertEqual(d["confidence"], 0.9)

    def test_separate_trajectory_per_track_id_sorted(self):
        m = TrajectoryManager()
        m.update(0, 0.0, [obj(5, (0, 0, 10, 10)), obj(2, (50, 50, 60, 60))])
        self.assertEqual([t.track_id for t in m.get_trajectories()], [2, 5])
        self.assertEqual(m.num_tracks, 2)

    def test_timestamp_hhmmss_for_long_videos(self):
        m = TrajectoryManager()
        m.update(100, 5025.0, [obj(1, (0, 0, 10, 10))])   # 1h 23m 45s
        self.assertEqual(m.get_trajectories()[0].points[0].to_dict()["timestamp"], "01:23:45")

    def test_duplicate_or_out_of_order_frames_are_ignored(self):
        m = TrajectoryManager()
        self.assertEqual(m.update(5, 0.5, [obj(1, (0, 0, 10, 10))]), 1)
        self.assertEqual(m.update(5, 0.5, [obj(1, (0, 0, 10, 10))]), 0)
        self.assertEqual(m.update(3, 0.3, [obj(1, (0, 0, 10, 10))]), 0)
        self.assertEqual(len(m.get_trajectories()[0].points), 1)

    def test_gap_detection_for_occlusion_and_reentry(self):
        m = TrajectoryManager(frame_stride=1)
        for f in (0, 1, 2, 8, 9):               # lost for frames 3..7
            m.update(f, f / 10, [obj(1, (f, 0, f + 10, 10))])
        t = m.get_trajectories()[0]
        self.assertEqual(t.gaps(), [{"last_seen_frame": 2, "reappeared_frame": 8, "lost_frames": 5,
                                     "lost_duration_sec": 0.6}])
        s = t.summary()
        self.assertEqual((s["num_gaps"], s["lost_frames"], s["num_observations"]), (1, 5, 5))

    def test_gap_math_respects_frame_stride(self):
        m = TrajectoryManager(frame_stride=3)
        for f in (0, 3, 6, 9):                  # consecutive processed frames: no gap
            m.update(f, f / 30, [obj(1, (0, 0, 10, 10))])
        self.assertEqual(m.get_trajectories()[0].gaps(), [])
        m.update(18, 0.6, [obj(1, (0, 0, 10, 10))])   # skipped processed frames 12 and 15
        self.assertEqual(m.get_trajectories()[0].summary()["lost_frames"], 2)

    def test_path_length_and_displacement(self):
        m = TrajectoryManager()
        m.update(0, 0.0, [obj(1, (0, 0, 2, 2))])        # center (1, 1)
        m.update(1, 0.1, [obj(1, (3, 0, 5, 2))])        # center (4, 1)
        m.update(2, 0.2, [obj(1, (3, 4, 5, 6))])        # center (4, 5)
        s = m.get_trajectories()[0].summary()
        self.assertEqual(s["path_length_px"], 7.0)             # 3 + 4
        self.assertEqual(s["net_displacement_px"], 5.0)        # 3-4-5 triangle
        self.assertEqual((s["start_center"], s["end_center"]), ([1.0, 1.0], [4.0, 5.0]))

    def test_class_is_majority_vote(self):
        m = TrajectoryManager()
        for f, (name, cid) in enumerate([("car", 2), ("truck", 7), ("car", 2), ("car", 2)]):
            m.update(f, f / 10, [obj(1, (0, 0, 10, 10), cls_name=name, cls_id=cid)])
        t = m.get_trajectories()[0]
        self.assertEqual((t.class_name, t.class_id), ("car", 2))
        self.assertEqual(t.class_counts, {"car": 3, "truck": 1})

    def test_min_observations_filter(self):
        m = TrajectoryManager()
        m.update(0, 0.0, [obj(1, (0, 0, 10, 10)), obj(2, (0, 0, 10, 10))])
        m.update(1, 0.1, [obj(1, (0, 0, 10, 10))])
        self.assertEqual([t.track_id for t in m.get_trajectories(min_observations=2)], [1])

    def test_export_is_json_serialisable(self):
        m = TrajectoryManager()
        m.update(0, 0.0, [obj(1, (0, 0, 10, 10))])
        m.update(1, 0.1, [obj(1, (2, 0, 12, 10))])
        t = m.get_trajectories()[0]
        payload = json.loads(json.dumps(t.to_dict(include_points=True)))
        self.assertEqual(len(payload["trajectory"]), 2)
        self.assertNotIn("trajectory", t.to_dict(include_points=False))


if __name__ == "__main__":
    unittest.main()