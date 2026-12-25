"""Event detection from movement analysis.

Events: stopping, stationary, left_turn, right_turn, u_turn, direction_change
(abrupt / swerve / gradual_curve) and straight_movement.

A turn is never decided from a single frame: it needs a run of consecutive
samples with a sustained angular rate, a minimum net heading change, a plausible
duration and a minimum travelled path. Left/right are from the *object's* point of
view (counter-clockwise on screen = left), assuming a top-down or oblique view.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import EventConfig
from .movement_analyzer import (MotionSegment, MovementAnalyzer, TrackMotion,
                                time_window_mean)
from .utils import evenly_subsample, get_logger, heading_to_label

log = get_logger("events")

EVENT_TYPES = ("stopping", "stationary", "left_turn", "right_turn", "u_turn",
               "direction_change", "straight_movement")


@dataclass
class Event:
    event_id: str = ""
    video_id: str = ""
    event_type: str = ""
    track_id: int = -1
    object_class: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    start_frame: int = 0
    end_frame: int = 0
    score: float = 0.0                       # heuristic 0-1, NOT a calibrated probability
    attributes: Dict[str, Any] = field(default_factory=dict)
    bboxes: List[Dict[str, Any]] = field(default_factory=list)
    trajectory_points: List[Dict[str, Any]] = field(default_factory=list)
    frame_refs: List[int] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id, "video_id": self.video_id, "event_type": self.event_type,
            "track_id": self.track_id, "object_class": self.object_class,
            "start_time": self.start_time, "end_time": self.end_time, "duration": self.duration,
            "start_frame": self.start_frame, "end_frame": self.end_frame, "score": self.score,
            "attributes": self.attributes, "bboxes": self.bboxes,
            "trajectory_points": self.trajectory_points, "frame_refs": self.frame_refs,
        }


@dataclass
class _Cand:
    lo: int          # window start (segment index)
    hi: int          # window end
    s: int           # refined start
    e: int           # refined end
    total: float     # net signed heading change (deg, + = counter-clockwise)
    duration: float
    path: float


def _runs(flags: np.ndarray) -> List[Tuple[bool, int, int]]:
    out: List[Tuple[bool, int, int]] = []
    if len(flags) == 0:
        return out
    start = 0
    for i in range(1, len(flags) + 1):
        if i == len(flags) or flags[i] != flags[start]:
            out.append((bool(flags[start]), start, i - 1))
            start = i
    return out


class EventDetector:
    def __init__(self, cfg: Optional[EventConfig] = None):
        self.cfg = cfg or EventConfig()

    # ------------------------------------------------------------------ #
    def detect_from_tracks(self, tracks, movement: MovementAnalyzer, video_id: str = "") -> List[Event]:
        return self.detect(movement.analyze_tracks(tracks), video_id)

    def detect(self, motions: List[TrackMotion], video_id: str = "") -> List[Event]:
        events: List[Event] = []
        for m in motions:
            for seg in m.segments:
                try:
                    events.extend(self._detect_segment(seg, m, video_id))
                except Exception as exc:
                    log.exception("Event detection failed for track %s: %s", m.track_id, exc)
        events = [e for e in events if e.score >= self.cfg.min_event_score]
        events.sort(key=lambda e: (e.start_time, e.track_id, e.event_type))
        for n, e in enumerate(events, 1):
            e.event_id = f"{video_id or 'video'}_evt_{n:05d}"
        log.info("Detected %d events", len(events))
        return events

    # ------------------------------------------------------------------ #
    def _detect_segment(self, seg: MotionSegment, m: TrackMotion, video_id: str) -> List[Event]:
        cfg = self.cfg
        t = seg.t
        events: List[Event] = []
        runs = _runs(seg.moving)
        for r, (is_moving, i0, i1) in enumerate(runs):
            count, dur = i1 - i0 + 1, float(t[i1] - t[i0])
            if not is_moving:
                prev = runs[r - 1] if r > 0 else None
                nxt = runs[r + 1] if r + 1 < len(runs) else None
                ev = self._stop_event(seg, m, video_id, i0, i1, count, dur, prev, nxt)
                if ev:
                    events.append(ev)
            elif count >= cfg.min_consecutive_samples:
                events.extend(self._moving_run_events(seg, m, video_id, i0, i1))
        return events

    # ----------------------------- stopping ---------------------------- #
    def _stop_event(self, seg, m, vid, i0, i1, count, dur, prev, nxt) -> Optional[Event]:
        cfg = self.cfg
        t = seg.t
        if count < cfg.min_stop_samples:
            return None
        resumed = nxt is not None
        prev_dur = float(t[prev[2]] - t[prev[1]]) if prev else 0.0
        if prev is not None and prev_dur >= cfg.min_moving_before_stop_s and dur >= cfg.min_stop_duration_s:
            etype, thr = "stopping", cfg.min_stop_duration_s
        elif prev is None and cfg.emit_stationary and dur >= cfg.stationary_min_duration_s:
            etype, thr = "stationary", cfg.stationary_min_duration_s
        else:
            return None
        attrs = {"stop_duration_s": dur, "resumed_moving": resumed,
                 "position": [float(seg.xs[i0:i1 + 1].mean()), float(seg.ys[i0:i1 + 1].mean())],
                 "moving_before_s": prev_dur}
        return self._make(seg, m, vid, etype, i0, i1, self._score(seg, i0, i1, dur, thr), attrs)

    # --------------------------- moving runs --------------------------- #
    def _moving_run_events(self, seg, m, vid, i0, i1) -> List[Event]:
        cfg = self.cfg
        t = seg.t[i0:i1 + 1]
        h = np.degrees(np.unwrap(np.radians(seg.heading[i0:i1 + 1])))
        hs = time_window_mean(t, h, cfg.heading_smooth_s)
        w = cfg.rate_window_s
        a = np.searchsorted(t, t - w / 2.0, side="left")
        b = np.searchsorted(t, t + w / 2.0, side="right") - 1
        dt = t[b] - t[a]
        rate = np.where(dt > 0, (hs[b] - hs[a]) / np.where(dt > 0, dt, 1.0), 0.0)

        # group consecutive "turning" samples of the same sign (short gaps bridged)
        groups: List[List[int]] = []
        last_idx, last_sign = None, 0
        for k in range(len(t)):
            if abs(rate[k]) < cfg.turn_rate_min_deg_s:
                continue
            sign = 1 if rate[k] > 0 else -1
            if groups and last_sign == sign and t[k] - t[last_idx] <= cfg.turn_gap_tolerance_s:
                groups[-1][1] = k
            else:
                groups.append([k, k])
            last_idx, last_sign = k, sign

        accepted: List[Tuple[str, str, _Cand]] = []     # (type, subtype, cand)
        minor: List[_Cand] = []
        for first, last in groups:
            if last - first + 1 < cfg.min_consecutive_samples:
                continue
            lo, hi = int(a[first]), int(b[last])
            total = float(hs[hi] - hs[lo])
            if abs(total) < cfg.direction_change_min_deg:
                continue
            dev = np.abs(hs[lo:hi + 1] - hs[lo])
            s = lo + max(int(np.argmax(dev >= 0.05 * abs(total))) - 1, 0)
            e = lo + int(np.argmax(dev >= 0.95 * abs(total)))
            e = max(e, s + 1)
            seg_lo, seg_hi = i0 + s, i0 + e
            path = float(np.hypot(np.diff(seg.xs[seg_lo:seg_hi + 1]), np.diff(seg.ys[seg_lo:seg_hi + 1])).sum())
            diag = np.nanmean([p.diag for p in seg.points[seg_lo:seg_hi + 1]])
            need = cfg.min_turn_path_px
            if math.isfinite(diag):
                need = max(need, cfg.min_turn_path_rel * diag)
            if path < need:
                log.debug("track %s: candidate rejected, path %.1f < %.1f", m.track_id, path, need)
                continue
            cand = _Cand(lo, hi, s, e, total, float(t[e] - t[s]), path)
            mag = abs(total)
            if self._max_chord_change(seg, i0 + lo, i0 + hi) >= cfg.abrupt_fraction * mag:
                accepted.append(("direction_change", "abrupt", cand))
                continue
            if mag >= cfg.uturn_min_deg and cand.duration <= cfg.max_turn_duration_s:
                accepted.append(("u_turn", "", cand))
            elif mag >= cfg.turn_min_deg:
                if cand.duration > cfg.max_turn_duration_s:
                    accepted.append(("direction_change", "gradual_curve", cand))
                elif cand.duration < cfg.min_turn_duration_s:
                    accepted.append(("direction_change", "abrupt", cand))
                else:
                    left = (total > 0) != cfg.invert_turn_direction
                    accepted.append(("left_turn" if left else "right_turn", "", cand))
            else:                                   # 30..45 deg
                if cand.duration < cfg.min_turn_duration_s:
                    accepted.append(("direction_change", "abrupt", cand))
                else:
                    minor.append(cand)

        events: List[Event] = []
        taken: List[Tuple[int, int]] = []
        for etype, sub, c in accepted:
            events.append(self._turn_event(seg, m, vid, i0, etype, sub, c))
            taken.append((c.lo, c.hi))

        # swerves: two opposite minor direction changes close together, small net change
        used = set()
        for p, q in zip(minor, minor[1:]):
            if id(p) in used or id(q) in used:
                continue
            gap = float(t[q.s] - t[p.e])
            if p.total * q.total < 0 and gap <= cfg.swerve_max_gap_s and abs(p.total + q.total) < cfg.turn_min_deg:
                merged = _Cand(p.lo, q.hi, p.s, q.e, p.total + q.total, float(t[q.e] - t[p.s]), p.path + q.path)
                ev = self._turn_event(seg, m, vid, i0, "direction_change", "swerve", merged)
                ev.attributes["first_change_deg"], ev.attributes["second_change_deg"] = p.total, q.total
                events.append(ev)
                taken.append((p.lo, q.hi))
                used.update((id(p), id(q)))
        taken.extend((c.lo, c.hi) for c in minor)

        if cfg.emit_straight:
            events.extend(self._straight_events(seg, m, vid, i0, i1, hs, t, taken))
        return events

    def _max_chord_change(self, seg: MotionSegment, g0: int, g1: int) -> float:
        """Largest heading change (deg) between the chords just before and just after a point,
        measured on the *unsmoothed* positions. Real turns spread the change over time; jumps do not."""
        t, w, best = seg.t, self.cfg.abrupt_window_s, 0.0
        for k in range(g0, g1 + 1):
            a = int(np.searchsorted(t, t[k] - w, side="left"))
            b = int(np.searchsorted(t, t[k] + w, side="right")) - 1
            if a >= k or b <= k:
                continue
            v1 = (seg.x[k] - seg.x[a], seg.y[k] - seg.y[a])
            v2 = (seg.x[b] - seg.x[k], seg.y[b] - seg.y[k])
            if math.hypot(*v1) < 3.0 or math.hypot(*v2) < 3.0:
                continue
            ang = math.degrees(math.atan2(v1[0] * v2[1] - v1[1] * v2[0], v1[0] * v2[0] + v1[1] * v2[1]))
            best = max(best, abs(ang))
        return best

    def _turn_event(self, seg, m, vid, i0, etype, sub, c: _Cand) -> Event:
        cfg = self.cfg
        g0, g1 = i0 + c.s, i0 + c.e
        mag = abs(c.total)
        thr = cfg.turn_min_deg if etype != "direction_change" else cfg.direction_change_min_deg
        attrs: Dict[str, Any] = {
            "angle_change_deg": c.total,
            "turn_direction_convention": "object_view (counter-clockwise on screen = left)",
            "path_length_px": c.path,
            "heading_before_deg": float(seg.heading[max(i0 + c.lo, 0)]),
            "heading_after_deg": float(seg.heading[min(i0 + c.hi, len(seg) - 1)]),
            "mean_speed_px_s": float(np.nanmean(seg.speed[g0:g1 + 1])),
        }
        if sub:
            attrs["subtype"] = sub
        if m.pixels_per_meter:
            attrs["mean_speed_kmh"] = attrs["mean_speed_px_s"] / m.pixels_per_meter * 3.6
        return self._make(seg, m, vid, etype, g0, g1, self._score(seg, g0, g1, mag, thr), attrs)

    # ----------------------------- straight ---------------------------- #
    def _straight_events(self, seg, m, vid, i0, i1, hs, t, taken) -> List[Event]:
        cfg = self.cfg
        n = len(t)
        blocked = np.zeros(n, dtype=bool)
        for lo, hi in taken:
            blocked[lo:hi + 1] = True
        out: List[Event] = []
        for is_blocked, s, e in _runs(blocked):
            if is_blocked:
                continue
            # trim margins next to events (heading still settling), not at run ends
            ts, te = t[s], t[e]
            if s > 0:
                s = int(np.searchsorted(t, ts + cfg.straight_margin_s, side="left"))
            if e < n - 1:
                e = int(np.searchsorted(t, te - cfg.straight_margin_s, side="right")) - 1
            if e - s + 1 < cfg.min_consecutive_samples or t[e] - t[s] < cfg.min_straight_duration_s:
                continue
            hseg = hs[s:e + 1]
            if float(np.max(np.abs(hseg - np.median(hseg)))) > cfg.straight_tolerance_deg:
                continue
            g0, g1 = i0 + s, i0 + e
            dist = float(math.hypot(seg.xs[g1] - seg.xs[g0], seg.ys[g1] - seg.ys[g0]))
            if dist < cfg.min_straight_distance_px:
                continue
            mean_h = float(np.nanmean(seg.heading[g0:g1 + 1]))
            attrs = {"heading_deg": mean_h, "direction": heading_to_label(mean_h),
                     "distance_px": dist, "mean_speed_px_s": float(np.nanmean(seg.speed[g0:g1 + 1])),
                     "heading_spread_deg": float(np.max(hseg) - np.min(hseg))}
            if m.pixels_per_meter:
                attrs["mean_speed_kmh"] = attrs["mean_speed_px_s"] / m.pixels_per_meter * 3.6
            out.append(self._make(seg, m, vid, "straight_movement", g0, g1,
                                  self._score(seg, g0, g1, float(t[e] - t[s]), cfg.min_straight_duration_s), attrs))
        return out

    # ------------------------------ helpers ---------------------------- #
    @staticmethod
    def _score(seg: MotionSegment, g0: int, g1: int, measure: float, threshold: float) -> float:
        """Heuristic: detector confidence x margin over the threshold (0.5 at threshold, 1 at 2x)."""
        conf = float(np.mean([p.confidence for p in seg.points[g0:g1 + 1]]))
        margin = 0.5 + 0.5 * (measure / threshold - 1.0) if threshold > 0 else 1.0
        return float(max(0.0, min(1.0, conf * max(0.5, min(1.0, margin)))))

    def _make(self, seg, m, vid, etype, g0, g1, score, attrs) -> Event:
        cfg = self.cfg
        pts = seg.points[g0:g1 + 1]
        traj = [{"frame": p.frame, "timestamp": p.timestamp, "cx": p.cx, "cy": p.cy} for p in pts]
        boxed = [p for p in pts if p.bbox is not None]
        bboxes = [{"frame": p.frame, "timestamp": p.timestamp, "bbox": list(p.bbox)}
                  for p in evenly_subsample(boxed, cfg.max_bboxes_per_event)]
        return Event(
            video_id=vid, event_type=etype, track_id=m.track_id, object_class=m.object_class,
            start_time=float(seg.t[g0]), end_time=float(seg.t[g1]),
            start_frame=int(seg.frames[g0]), end_frame=int(seg.frames[g1]),
            score=score, attributes=attrs, bboxes=bboxes,
            trajectory_points=evenly_subsample(traj, cfg.max_trajectory_points),
            frame_refs=[int(f) for f in evenly_subsample(list(seg.frames[g0:g1 + 1]), cfg.max_frame_refs)],
        )