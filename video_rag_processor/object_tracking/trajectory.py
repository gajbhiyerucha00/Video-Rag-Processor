"""
Trajectory storage.

For every tracked object we keep its movement history as timestamped bounding-box
centers, plus summary statistics (duration, gaps where the object was lost, path length).
Independent of YOLO/Ultralytics: it only consumes `TrackedObject`-like objects.
"""
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from .utils import bbox_center, euclidean, seconds_to_timestamp


@dataclass(slots=True)
class TrackPoint:
    """One observation of a tracked object in one processed frame."""
    frame_index: int
    timestamp_sec: float
    bbox: Tuple[float, float, float, float]      # (x1, y1, x2, y2)
    center: Tuple[float, float]                  # (cx, cy)
    confidence: float
    class_id: int
    class_name: str

    def to_dict(self) -> dict:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 3),
            "timestamp": seconds_to_timestamp(self.timestamp_sec),
            "bbox": [round(v, 1) for v in self.bbox],
            "center": [round(v, 1) for v in self.center],
            "confidence": round(self.confidence, 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
        }


class Trajectory:
    """Ordered movement history of a single track ID."""

    def __init__(self, track_id: int, frame_stride: int = 1):
        self.track_id = track_id
        self.frame_stride = frame_stride
        self.points: List[TrackPoint] = []
        self._class_counts: Counter = Counter()
        self._class_ids: Dict[str, int] = {}

    def add(self, point: TrackPoint) -> bool:
        """Append an observation. Returns False (and ignores it) if it is not newer than the last one."""
        if self.points and point.frame_index <= self.points[-1].frame_index:
            return False
        self.points.append(point)
        self._class_counts[point.class_name] += 1
        self._class_ids[point.class_name] = point.class_id
        return True

    # ---- class ----
    @property
    def class_name(self) -> str:
        """Most frequently observed class (a detector can flip between e.g. car/truck)."""
        if not self._class_counts:
            return "unknown"
        return sorted(self._class_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    @property
    def class_id(self) -> int:
        return self._class_ids.get(self.class_name, -1)

    @property
    def class_counts(self) -> Dict[str, int]:
        return dict(self._class_counts)

    # ---- time ----
    @property
    def first_frame(self) -> int:
        return self.points[0].frame_index

    @property
    def last_frame(self) -> int:
        return self.points[-1].frame_index

    def gaps(self) -> List[dict]:
        """
        Periods where the track was lost and later recovered (occlusion, leaving and re-entering
        the frame). A gap is any jump larger than one processed-frame step.
        """
        gaps = []
        for prev, cur in zip(self.points, self.points[1:]):
            lost = (cur.frame_index - prev.frame_index) // self.frame_stride - 1
            if lost > 0:
                gaps.append({
                    "last_seen_frame": prev.frame_index,
                    "reappeared_frame": cur.frame_index,
                    "lost_frames": lost,
                    "lost_duration_sec": round(cur.timestamp_sec - prev.timestamp_sec, 3),
                })
        return gaps

    # ---- geometry ----
    def path_length(self) -> float:
        return sum(euclidean(a.center, b.center) for a, b in zip(self.points, self.points[1:]))

    def net_displacement(self) -> float:
        return euclidean(self.points[0].center, self.points[-1].center) if self.points else 0.0

    # ---- export ----
    def summary(self) -> dict:
        first, last = self.points[0], self.points[-1]
        gaps = self.gaps()
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "class_counts": self.class_counts,
            "first_frame": first.frame_index,
            "last_frame": last.frame_index,
            "first_timestamp_sec": round(first.timestamp_sec, 3),
            "last_timestamp_sec": round(last.timestamp_sec, 3),
            "first_timestamp": seconds_to_timestamp(first.timestamp_sec),
            "last_timestamp": seconds_to_timestamp(last.timestamp_sec),
            "duration_sec": round(last.timestamp_sec - first.timestamp_sec, 3),
            "num_observations": len(self.points),
            "num_gaps": len(gaps),
            "lost_frames": sum(g["lost_frames"] for g in gaps),
            "mean_confidence": round(sum(p.confidence for p in self.points) / len(self.points), 4),
            "path_length_px": round(self.path_length(), 1),
            "net_displacement_px": round(self.net_displacement(), 1),
            "start_center": [round(v, 1) for v in first.center],
            "end_center": [round(v, 1) for v in last.center],
        }

    def to_dict(self, include_points: bool = True) -> dict:
        data = self.summary()
        data["gaps"] = self.gaps()
        if include_points:
            data["trajectory"] = [p.to_dict() for p in self.points]
        return data


class TrajectoryManager:
    """Collects observations frame by frame and groups them into one Trajectory per track ID."""

    def __init__(self, frame_stride: int = 1):
        self.frame_stride = frame_stride
        self._trajectories: Dict[int, Trajectory] = {}

    def update(self, frame_index: int, timestamp_sec: float, objects: Iterable) -> int:
        """Record every tracked object seen in this frame. Returns how many observations were stored."""
        stored = 0
        for obj in objects:
            traj = self._trajectories.get(obj.track_id)
            if traj is None:
                traj = self._trajectories[obj.track_id] = Trajectory(obj.track_id, self.frame_stride)
            point = TrackPoint(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                bbox=tuple(float(v) for v in obj.bbox),
                center=bbox_center(obj.bbox),
                confidence=float(obj.confidence),
                class_id=int(obj.class_id),
                class_name=str(obj.class_name),
            )
            stored += int(traj.add(point))
        return stored

    @property
    def num_tracks(self) -> int:
        return len(self._trajectories)

    def get_trajectories(self, min_observations: int = 1) -> List[Trajectory]:
        """All trajectories with at least `min_observations` points, ordered by track ID."""
        return [t for _, t in sorted(self._trajectories.items()) if len(t.points) >= min_observations]

    def get(self, track_id: int) -> Optional[Trajectory]:
        return self._trajectories.get(track_id)