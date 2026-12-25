"""Track loading (several layouts), configuration and result storage."""
import csv
import json

import pytest

from advanced_extraction.config import PipelineConfig
from advanced_extraction.event_detector import EventDetector
from advanced_extraction.exceptions import ConfigError, TrackDataError
from advanced_extraction.metadata_manager import MetadataManager
from advanced_extraction.movement_analyzer import MovementAnalyzer
from advanced_extraction.track_loader import load_tracks

from .helpers import build_path, make_track


def test_load_track_centric_json(tmp_path):
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"video_id": "v1", "fps": 25, "tracks": [
        {"track_id": 3, "class_name": "car", "points": [
            {"frame": 10, "bbox": [0, 0, 10, 10], "confidence": 0.9},
            {"frame": 11, "timestamp": 0.44, "bbox": [2, 0, 12, 10], "confidence": 0.8}]}]}))
    ts = load_tracks(f)
    p = ts.tracks[0].points
    assert ts.video_id == "v1" and ts.tracks[0].object_class == "car"
    assert p[0].timestamp == pytest.approx(0.4) and p[1].timestamp == 0.44 and p[0].frame == 10


def test_load_frame_centric_json_with_aliases_and_class_ids(tmp_path):
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"fps": 30, "names": {"2": "car"}, "frames": [
        {"frame_index": 0, "detections": [{"id": 1, "class": 2, "xyxy": [0, 0, 10, 10], "conf": 0.7},
                                          {"bbox": [5, 5, 9, 9]}]},                 # no track id -> ignored
        {"frame_index": 1, "detections": [{"id": 1, "class": 2, "xyxy": [1, 0, 11, 10], "conf": 0.8}]}]}))
    ts = load_tracks(f)
    assert len(ts.tracks) == 1 and ts.tracks[0].object_class == "car"
    assert ts.stats["skipped_no_track_id"] == 1
    assert ts.tracks[0].points[1].timestamp == pytest.approx(1 / 30)


def test_load_csv(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("frame,timestamp,track_id,class_name,x1,y1,x2,y2,confidence\n"
                 "0,0.0,7,bus,0,0,20,10,0.9\n1,0.04,7,bus,2,0,22,10,0.9\n")
    ts = load_tracks(f)
    assert ts.tracks[0].track_id == 7 and len(ts.tracks[0].points) == 2


def test_loader_errors_are_explicit(tmp_path):
    with pytest.raises(TrackDataError):
        load_tracks(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(TrackDataError):
        load_tracks(bad)
    empty = tmp_path / "e.json"
    empty.write_text(json.dumps({"tracks": []}))
    with pytest.raises(TrackDataError):
        load_tracks(empty)


def test_malformed_points_are_skipped_not_fatal(tmp_path):
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"fps": 25, "tracks": [{"track_id": 1, "class_name": "car", "points": [
        {"frame": 0, "bbox": [0, 0, 10, 10]}, {"frame": "x"}, {"frame": 1, "bbox": [5, 5, 1, 1]},
        {"frame": 2, "bbox": [1, 0, 11, 10]}]}]}))
    ts = load_tracks(f)
    assert [p.frame for p in ts.tracks[0].points] == [0, 2] and ts.stats["skipped_points"] == 2


def test_config_roundtrip_and_validation(tmp_path):
    cfg = PipelineConfig()
    cfg.events.turn_min_deg = 50
    path = tmp_path / "c.json"
    cfg.save_json(path)
    assert PipelineConfig.from_json(path).events.turn_min_deg == 50
    with pytest.raises(ConfigError):
        PipelineConfig.from_dict({"events": {"nonsense": 1}})
    with pytest.raises(ConfigError):
        PipelineConfig.from_dict({"mode": "bogus"})
    with pytest.raises(ConfigError):
        PipelineConfig.from_dict({"events": {"turn_min_deg": 200}})


def test_module_switches_follow_mode_and_overrides():
    cfg = PipelineConfig()
    assert cfg.resolve_modules("cctv") == dict(movement=True, events=True, plates=True, lecture=False)
    assert cfg.resolve_modules("lecture") == dict(movement=False, events=False, plates=False, lecture=True)
    cfg.enable_plates = False
    cfg.enable_lecture_ocr = True
    assert cfg.resolve_modules("cctv") == dict(movement=True, events=True, plates=False, lecture=True)
    cfg.enable_movement, cfg.enable_events = False, True
    assert cfg.resolve_modules("cctv")["movement"] is True      # events need movement


def test_storage_schema_files_and_search_records(tmp_path):
    cfg = PipelineConfig()
    cfg.storage.output_root = str(tmp_path)
    tr = make_track(build_path([(0, 0, 2, 150), (0, 90, 1.5, 150), (90, 90, 2, 150)]), track_id=5)
    events = EventDetector().detect(MovementAnalyzer().analyze_tracks([tr]), "vidX")
    mm = MetadataManager(cfg.storage, "vidX")
    mm.save_events(events)
    data = json.loads((tmp_path / "vidX" / "events.json").read_text())
    assert data["schema_version"] == "1.0" and data["video_id"] == "vidX" and data["count"] == len(events)
    item = [i for i in data["items"] if i["event_type"] == "right_turn"][0]
    for key in ("event_id", "track_id", "object_class", "start_time", "end_time", "start_frame",
                "end_frame", "bboxes", "trajectory_points", "frame_refs"):
        assert key in item
    rows = list(csv.DictReader(open(tmp_path / "vidX" / "events.csv", encoding="utf-8")))
    assert len(rows) == len(events) and "angle_change_deg" in rows[0]
    recs = mm.build_search_records("vidX", events, [], [])
    assert recs and all(r["video_id"] == "vidX" and "start_frame" in r for r in recs)
    mm.save_search_records(recs)
    assert (tmp_path / "vidX" / "search_records.jsonl").exists()


def test_load_phase4_trajectories_json_format(tmp_path):
    """Layout written by object_tracking/trajectory.py (string `timestamp` next to numeric `timestamp_sec`)."""
    def pt(f, x, cls="car"):
        return {"frame_index": f, "timestamp_sec": round(f / 29.97, 3), "timestamp": "00:00:%06.3f" % (f / 29.97),
                "bbox": [x, 100.0, x + 60.0, 140.0], "center": [x + 30.0, 120.0], "confidence": 0.8,
                "class_id": 2, "class_name": cls}
    doc = {"video": {"fps": 29.97}, "tracks": [
        {"track_id": 4, "class_id": 2, "class_name": "car", "num_observations": 3, "gaps": [],
         "trajectory": [pt(0, 10.0), pt(3, 20.0), pt(6, 30.0)]},
        {"track_id": 9, "class_name": "truck", "trajectory": [pt(3, 50.0, "truck"), pt(6, 60.0, "truck")]}]}
    f = tmp_path / "trajectories.json"
    f.write_text(json.dumps(doc))
    ts = load_tracks(f, video_id="clip")
    assert [t.track_id for t in ts.tracks] == [4, 9] and ts.video_id == "clip"
    p = ts.tracks[0].points
    assert [q.frame for q in p] == [0, 3, 6] and p[1].timestamp == pytest.approx(0.1, abs=1e-3)
    assert p[1].bbox == (20.0, 100.0, 80.0, 140.0) and ts.tracks[1].object_class == "truck"
    assert ts.stats["skipped_points"] == 0