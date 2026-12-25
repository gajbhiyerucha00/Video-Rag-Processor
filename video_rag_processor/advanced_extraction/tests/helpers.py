"""Test helpers: build trajectories from geometry (test inputs only; the module never fabricates events)."""
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from advanced_extraction.track_loader import Track, TrackPoint


def build_path(segments: Sequence[Tuple[float, float, float, float]], fps: float = 25.0,
               start: Tuple[float, float] = (100.0, 100.0)) -> List[Tuple[float, float]]:
    """segments: (heading_start_deg, heading_end_deg, duration_s, speed_px_s).
    Headings use *screen* coordinates (y down): 0 = right, +90 = down on screen. This is written
    independently of the module under test (which uses y-up headings)."""
    x, y = start
    xy = [(x, y)]
    for th0, th1, dur, speed in segments:
        n = int(round(dur * fps))
        for k in range(n):
            th = np.radians(th0 + (th1 - th0) * (k + 1) / n)
            x += speed / fps * np.cos(th)
            y += speed / fps * np.sin(th)
            xy.append((x, y))
    return xy


def make_track(xy, fps=25.0, track_id=1, cls="car", size=(80, 40), start_frame=0, conf=0.9,
               drop: Optional[Sequence[int]] = None, jitter=0.0, seed=0) -> Track:
    rng = np.random.default_rng(seed)
    drop = set(drop or [])
    pts = []
    for i, (x, y) in enumerate(xy):
        if i in drop:
            continue
        if jitter:
            x += rng.normal(0, jitter)
            y += rng.normal(0, jitter)
        f = start_frame + i
        w, h = size
        pts.append(TrackPoint(f, f / fps, x, y, (x - w / 2, y - h / 2, x + w / 2, y + h / 2), conf, cls))
    t = Track(track_id, pts)
    t.finalize()
    return t


def make_video(path: Path, n_frames=100, fps=25, size=(320, 240), painter=None) -> Path:
    import cv2
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert w.isOpened(), "cannot create test video (mp4v codec missing?)"
    for i in range(n_frames):
        frame = np.full((size[1], size[0], 3), 127, np.uint8)
        if painter:
            frame = painter(i, frame)
        w.write(frame)
    w.release()
    return path