"""Movement analysis, turn / stop / straight detection, timestamps and ID association."""
from advanced_extraction.config import EventConfig, MovementConfig
from advanced_extraction.event_detector import EventDetector
from advanced_extraction.movement_analyzer import MovementAnalyzer

from .helpers import build_path, make_track

FPS = 25.0


def run(track, ecfg=None, mcfg=None):
    motions = MovementAnalyzer(mcfg).analyze_tracks([track])
    return EventDetector(ecfg).detect(motions, "vid"), motions


def types(events):
    return [e.event_type for e in events]


# ---------------------------------------------------------------- turns --
def test_right_turn_detected():
    # moving right, then turning toward the bottom of the screen = right turn (object's view)
    tr = make_track(build_path([(0, 0, 2, 150), (0, 90, 1.5, 150), (90, 90, 2, 150)]))
    ev, _ = run(tr)
    turns = [e for e in ev if e.event_type in ("left_turn", "right_turn", "u_turn")]
    assert types(turns) == ["right_turn"]
    assert abs(abs(turns[0].attributes["angle_change_deg"]) - 90) < 8
    assert turns[0].attributes["angle_change_deg"] < 0
    assert 1.5 <= turns[0].start_time <= 2.5 and 3.0 <= turns[0].end_time <= 4.0


def test_left_turn_detected():
    tr = make_track(build_path([(0, 0, 2, 150), (0, -90, 1.5, 150), (-90, -90, 2, 150)]))
    ev, _ = run(tr)
    assert [e for e in ev if "turn" in e.event_type][0].event_type == "left_turn"


def test_invert_turn_direction_flag():
    tr = make_track(build_path([(0, 0, 2, 150), (0, -90, 1.5, 150), (-90, -90, 2, 150)]))
    ev, _ = run(tr, EventConfig(invert_turn_direction=True))
    assert [e for e in ev if "turn" in e.event_type][0].event_type == "right_turn"


def test_turn_survives_jitter_and_missing_detections():
    xy = build_path([(0, 0, 2, 150), (0, 90, 1.5, 150), (90, 90, 2, 150)])
    tr = make_track(xy, jitter=1.0, drop=[10, 11, 12, 30, 31, 55, 56, 57, 58, 70])
    ev, _ = run(tr)
    assert "right_turn" in types(ev)
    assert "left_turn" not in types(ev)


def test_u_turn():
    tr = make_track(build_path([(0, 0, 2, 120), (0, 180, 2.5, 120), (180, 180, 2, 120)]))
    ev, _ = run(tr)
    assert "u_turn" in types(ev)


def test_gentle_curve_below_threshold_is_not_a_turn():
    tr = make_track(build_path([(0, 0, 2, 150), (0, 25, 3, 150), (25, 25, 2, 150)]))
    ev, _ = run(tr)
    assert not [e for e in ev if e.event_type in ("left_turn", "right_turn", "u_turn")]


def test_instant_heading_jump_is_direction_change_not_turn():
    # e.g. a tracker ID switch: heading flips 90 deg between two frames
    xy = build_path([(0, 0, 2, 150)])
    x, y = xy[-1]
    xy += [(x, y + 6.0 * (k + 1)) for k in range(50)]
    ev, _ = run(make_track(xy))
    assert "right_turn" not in types(ev) and "left_turn" not in types(ev)
    dc = [e for e in ev if e.event_type == "direction_change"]
    assert dc and dc[0].attributes["subtype"] == "abrupt"


def test_single_wobble_does_not_create_event():
    xy = build_path([(0, 0, 5, 150)])
    xy[60] = (xy[60][0], xy[60][1] + 12)            # one bad frame
    ev, _ = run(make_track(xy))
    assert not [e for e in ev if e.event_type not in ("straight_movement",)]


# ------------------------------------------------------ stop / straight --
def test_stopping_and_straight_segments():
    tr = make_track(build_path([(0, 0, 2, 150), (0, 0, 3, 0), (0, 0, 2, 150)]))
    ev, _ = run(tr)
    stops = [e for e in ev if e.event_type == "stopping"]
    assert len(stops) == 1
    assert 1.8 <= stops[0].start_time <= 2.6 and 4.4 <= stops[0].end_time <= 5.1
    assert stops[0].attributes["resumed_moving"] is True
    assert types(ev).count("straight_movement") == 2


def test_stationary_object_with_jitter():
    xy = [(200.0, 120.0)] * 125
    ev, motions = run(make_track(xy, jitter=0.8))
    assert types(ev) == ["stationary"]
    assert motions[0].summary()["moving_fraction"] < 0.05


def test_pure_straight_movement_direction_and_speed():
    tr = make_track(build_path([(0, 0, 5, 150)]))
    ev, motions = run(tr)
    assert types(ev) == ["straight_movement"]
    s = motions[0].summary()
    assert s["net_direction"] == "right"
    assert abs(s["mean_speed_px_s"] - 150) < 10


def test_speed_kmh_with_calibration():
    tr = make_track(build_path([(0, 0, 4, 100)]))
    m = MovementAnalyzer(MovementConfig(pixels_per_meter=10.0)).analyze_tracks([tr])[0]
    assert abs(m.summary()["mean_speed_kmh"] - 36.0) < 3.0      # 100 px/s / 10 px/m = 10 m/s


def test_short_track_is_skipped_gracefully():
    tr = make_track(build_path([(0, 0, 0.2, 150)]))
    ev, motions = run(tr)
    assert ev == [] and motions[0].skipped_reason


def test_track_without_bbox_uses_absolute_thresholds():
    tr = make_track(build_path([(0, 0, 4, 150)]))
    for p in tr.points:
        p.bbox = None
    ev, motions = run(tr)
    assert types(ev) == ["straight_movement"] and not motions[0].segments[0].used_relative


# ---------------------------------------- timestamps / ID association ----
def test_event_metadata_timestamps_frames_and_track_id():
    start = 500
    tr = make_track(build_path([(0, 0, 2, 150), (0, 90, 1.5, 150), (90, 90, 2, 150)]),
                    track_id=42, cls="truck", start_frame=start)
    ev, _ = run(tr)
    turn = [e for e in ev if e.event_type == "right_turn"][0]
    assert turn.track_id == 42 and turn.object_class == "truck" and turn.video_id == "vid"
    assert abs(turn.start_time - turn.start_frame / FPS) < 1e-9
    assert abs(turn.end_time - turn.end_frame / FPS) < 1e-9
    observed = {p.frame for p in tr.points}
    assert set(turn.frame_refs) <= observed and turn.start_frame >= start
    assert all(tp["frame"] in observed and abs(tp["timestamp"] - tp["frame"] / FPS) < 1e-9
               for tp in turn.trajectory_points)
    assert turn.bboxes and turn.bboxes[0]["frame"] >= turn.start_frame
    assert turn.event_id.startswith("vid_evt_")


def test_gap_splits_track_and_never_interpolates_events_across_it():
    xy = build_path([(0, 0, 6, 150)])
    tr = make_track(xy, drop=list(range(60, 100)))               # 1.6 s hole
    ev, motions = run(tr)
    assert len(motions[0].segments) == 2
    for e in ev:                                                  # no event spans the hole
        assert not (e.start_time < 2.4 and e.end_time > 4.0)