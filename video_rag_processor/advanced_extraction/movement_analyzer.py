"""Movement analysis: smoothed kinematics (speed, heading, moving/stopped) per track.

Works on real timestamps and the observed points only (no interpolation).
Image-coordinate convention: heading 0 deg = right, 90 deg = up on screen
(y axis is flipped so positive heading change = counter-clockwise on screen).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import MovementConfig
from .track_loader import Track, TrackPoint
from .utils import get_logger, heading_to_label

log = get_logger("movement")


def time_window_mean(t: np.ndarray, v: np.ndarray, window: float) -> np.ndarray:
    """Centred moving average over a time window (works for irregular sampling)."""
    if window <= 0 or len(t) == 0:
        return v.astype(float).copy()
    lo = np.searchsorted(t, t - window / 2.0, side="left")
    hi = np.searchsorted(t, t + window / 2.0, side="right")
    cs = np.concatenate(([0.0], np.cumsum(v, dtype=float)))
    return (cs[hi] - cs[lo]) / (hi - lo)


def time_window_slope(t: np.ndarray, v: np.ndarray, window: float
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slope of v over [t-w/2, t+w/2] using the first/last sample inside the window.
    Returns (slope, lo_idx, hi_idx); slope is NaN where the window has no extent."""
    lo = np.searchsorted(t, t - window / 2.0, side="left")
    hi = np.searchsorted(t, t + window / 2.0, side="right") - 1
    dt = t[hi] - t[lo]
    ok = dt > 0
    slope = np.full(len(t), np.nan)
    slope[ok] = (v[hi][ok] - v[lo][ok]) / dt[ok]
    return slope, lo, hi


@dataclass
class MotionSegment:
    """A gap-free stretch of one track with its kinematic arrays."""
    points: List[TrackPoint]
    frames: np.ndarray
    t: np.ndarray
    x: np.ndarray            # raw reference point
    y: np.ndarray
    xs: np.ndarray           # smoothed
    ys: np.ndarray
    speed: np.ndarray        # px/s
    speed_rel: np.ndarray    # bbox diagonals / s (NaN if no bbox)
    heading: np.ndarray      # degrees, NaN when undefined
    moving: np.ndarray       # bool
    used_relative: bool = True

    def __len__(self) -> int:
        return len(self.t)


@dataclass
class TrackMotion:
    track_id: int
    object_class: str
    segments: List[MotionSegment] = field(default_factory=list)
    n_points: int = 0
    skipped_reason: Optional[str] = None
    pixels_per_meter: Optional[float] = None

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"track_id": self.track_id, "object_class": self.object_class,
                               "n_points": self.n_points, "n_segments": len(self.segments)}
        if not self.segments:
            out["skipped_reason"] = self.skipped_reason
            return out
        segs = self.segments
        path = sum(float(np.hypot(np.diff(s.xs), np.diff(s.ys)).sum()) for s in segs)
        first, last = segs[0], segs[-1]
        net = (last.xs[-1] - first.xs[0], last.ys[-1] - first.ys[0])
        net_dist = math.hypot(*net)
        speeds = np.concatenate([s.speed[np.isfinite(s.speed)] for s in segs]) if segs else np.array([])
        moving = np.concatenate([s.moving for s in segs])
        rel = np.concatenate([s.speed_rel[np.isfinite(s.speed_rel)] for s in segs])
        heading = math.degrees(math.atan2(-net[1], net[0])) if net_dist > 0 else None
        out.update({
            "start_time": float(first.t[0]), "end_time": float(last.t[-1]),
            "start_frame": int(first.frames[0]), "end_frame": int(last.frames[-1]),
            "duration_s": float(last.t[-1] - first.t[0]),
            "path_length_px": path, "net_displacement_px": net_dist,
            "mean_speed_px_s": float(speeds.mean()) if speeds.size else None,
            "max_speed_px_s": float(speeds.max()) if speeds.size else None,
            "mean_speed_rel": float(rel.mean()) if rel.size else None,
            "moving_fraction": float(moving.mean()) if moving.size else None,
            "net_heading_deg": heading, "net_direction": heading_to_label(heading),
        })
        if self.pixels_per_meter and speeds.size:
            out["mean_speed_kmh"] = float(speeds.mean() / self.pixels_per_meter * 3.6)
            out["max_speed_kmh"] = float(speeds.max() / self.pixels_per_meter * 3.6)
        return out


class MovementAnalyzer:
    def __init__(self, cfg: Optional[MovementConfig] = None):
        self.cfg = cfg or MovementConfig()

    # ------------------------------------------------------------------ #
    def analyze_tracks(self, tracks: List[Track]) -> List[TrackMotion]:
        wanted = {c.lower() for c in self.cfg.analyze_classes} if self.cfg.analyze_classes else None
        out = []
        for tr in tracks:
            if wanted and tr.object_class.lower() not in wanted:
                continue
            try:
                out.append(self.analyze_track(tr))
            except Exception as exc:  # one bad track must not stop the video
                log.exception("Movement analysis failed for track %s: %s", tr.track_id, exc)
        return out

    def analyze_track(self, track: Track) -> TrackMotion:
        cfg = self.cfg
        motion = TrackMotion(track.track_id, track.object_class, n_points=len(track.points),
                             pixels_per_meter=cfg.pixels_per_meter)
        pts: List[TrackPoint] = []
        for p in track.points:             # enforce strictly increasing time
            if not pts or p.timestamp > pts[-1].timestamp:
                pts.append(p)
        if len(pts) < cfg.min_track_points:
            motion.skipped_reason = f"too few points ({len(pts)} < {cfg.min_track_points})"
            log.debug("Track %s skipped: %s", track.track_id, motion.skipped_reason)
            return motion

        # split at large time gaps (occlusions / lost tracking)
        groups: List[List[TrackPoint]] = [[pts[0]]]
        for prev, cur in zip(pts, pts[1:]):
            if cur.timestamp - prev.timestamp > cfg.max_gap_s:
                groups.append([])
            groups[-1].append(cur)

        for g in groups:
            if len(g) < cfg.min_track_points or g[-1].timestamp - g[0].timestamp < cfg.min_track_duration_s:
                continue
            motion.segments.append(self._analyze_segment(g))
        if not motion.segments:
            motion.skipped_reason = "no continuous segment long enough"
            log.debug("Track %s skipped: %s", track.track_id, motion.skipped_reason)
        return motion

    # ------------------------------------------------------------------ #
    def _analyze_segment(self, pts: List[TrackPoint]) -> MotionSegment:
        cfg = self.cfg
        t = np.array([p.timestamp for p in pts], dtype=float)
        frames = np.array([p.frame for p in pts], dtype=int)
        xy = np.array([p.ref_xy(cfg.reference_point) for p in pts], dtype=float)
        x, y = xy[:, 0], xy[:, 1]
        diag = np.array([p.diag for p in pts], dtype=float)

        med_dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        floor = 3.0 * med_dt                       # always span >= ~3 samples
        pos_w = max(cfg.position_smooth_s, floor)
        vel_w = max(cfg.velocity_window_s, floor)

        xs = time_window_mean(t, x, pos_w)
        ys = time_window_mean(t, y, pos_w)
        vx, _, _ = time_window_slope(t, xs, vel_w)
        vy, _, _ = time_window_slope(t, ys, vel_w)
        speed = np.hypot(vx, vy)
        heading = np.degrees(np.arctan2(-vy, vx))

        have_diag = bool(np.all(np.isfinite(diag)))
        use_rel = cfg.speed_mode == "relative" and have_diag
        if cfg.speed_mode == "relative" and not have_diag:
            log.debug("bbox missing for some points; using absolute speed thresholds")
        diag_s = time_window_mean(t, diag, pos_w) if have_diag else np.full(len(t), np.nan)
        speed_rel = speed / diag_s if have_diag else np.full(len(t), np.nan)

        metric = speed_rel if use_rel else speed
        stop_thr = cfg.stop_speed_rel if use_rel else cfg.stop_speed_px_s
        move_thr = cfg.move_speed_rel if use_rel else cfg.move_speed_px_s

        moving = np.zeros(len(t), dtype=bool)
        state: Optional[bool] = None
        for i, v in enumerate(metric):          # hysteresis: avoids flicker near the threshold
            if not math.isfinite(v):
                moving[i] = False if state is None else state
                continue
            if state is None:
                state = v >= move_thr
            elif state and v < stop_thr:
                state = False
            elif (not state) and v >= move_thr:
                state = True
            moving[i] = state
        moving &= np.isfinite(heading)
        heading = np.where(moving, heading, np.nan)

        return MotionSegment(points=pts, frames=frames, t=t, x=x, y=y, xs=xs, ys=ys,
                             speed=speed, speed_rel=speed_rel, heading=heading,
                             moving=moving, used_relative=use_rel)