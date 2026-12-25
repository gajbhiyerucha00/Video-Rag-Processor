"""Shared test helpers: settings, tiny real videos, fake Phase 7 backends, fake processed-data on disk."""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from video_agent.config import AgentSettings
from video_agent.models import Evidence, RAGRequest, RAGResult, Segment
from video_agent.stages import Stage


def make_settings(tmp_path: Path, **sections: Dict[str, Any]) -> AgentSettings:
    data = {"paths": {"project_root": str(tmp_path)}, "phase7": {"backend": "mock"},
            "pipeline": {"synchronous": True}}
    for k, v in sections.items():
        data.setdefault(k, {}).update(v)
    return AgentSettings.from_dict(data)


def make_video(path: Path, n_frames: int = 30, fps: int = 25, size=(160, 120)) -> Path:
    import cv2
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert w.isOpened(), "cannot create test video (mp4v codec missing?)"
    for i in range(n_frames):
        frame = np.full((size[1], size[0], 3), 40 + i * 3 % 200, np.uint8)
        cv2.rectangle(frame, (10 + i, 30), (50 + i, 70), (0, 0, 255), -1)
        w.write(frame)
    w.release()
    return path


def write_processed_data(root: Path, video_id: str, *, events=True, plates=False, lecture=False,
                         transcript=False, tracks=True, embeddings=True) -> None:
    """Create the files earlier phases would have written (so artifact detection and the mock backend have data)."""
    proc, aud, adv = root / "processed_videos" / video_id, root / "audio_processed" / video_id, \
        root / "advanced_processed" / video_id
    proc.mkdir(parents=True, exist_ok=True)
    (proc / "metadata.json").write_text("{}")
    if embeddings:
        (proc / "embeddings").mkdir(exist_ok=True)
        np.save(proc / "embeddings" / "embeddings.npy", np.zeros((2, 4), np.float32))
    if tracks:
        (proc / "tracking").mkdir(exist_ok=True)
        (proc / "tracking" / "trajectories.json").write_text(json.dumps({"tracks": []}))
    adv.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    if events:
        (adv / "events.json").write_text(json.dumps({"items": []}))
        records += [
            {"record_type": "event", "record_id": f"{video_id}_evt_00001", "video_id": video_id, "start_time": 12.4,
             "end_time": 14.1, "start_frame": 310, "end_frame": 352, "track_id": 7, "event_type": "left_turn",
             "text": "car (track 7) left turn (90 degrees) from 12.40s to 14.10s"},
            {"record_type": "event", "record_id": f"{video_id}_evt_00002", "video_id": video_id, "start_time": 30.0,
             "end_time": 41.0, "start_frame": 750, "end_frame": 1025, "track_id": 9, "event_type": "stopping",
             "text": "truck (track 9) stopping from 30.00s to 41.00s"}]
    if plates:
        (adv / "plates.json").write_text(json.dumps({"items": []}))
        records.append({"record_type": "license_plate", "record_id": f"{video_id}_plate_0001", "video_id": video_id,
                        "start_time": 20.0, "end_time": 22.0, "start_frame": 500, "end_frame": 550, "track_id": 7,
                        "text": "license plate MH12AB1234 on car (track 7)"})
    if lecture:
        (adv / "lecture_text.json").write_text(json.dumps({"items": []}))
        records.append({"record_type": "lecture_text", "record_id": f"{video_id}_seg_0001", "video_id": video_id,
                        "start_time": 60.0, "end_time": 90.0, "start_frame": 1500, "end_frame": 2250,
                        "text": "Database Normalization\nFirst normal form removes repeating groups"})
    (adv / "search_records.jsonl").write_text("\n".join(json.dumps(r) for r in records) + ("\n" if records else ""))
    (adv / "extraction_summary.json").write_text(json.dumps({"counts": {
        "events": 2 if events else 0, "plates": 1 if plates else 0, "lecture_segments": 1 if lecture else 0}}))
    if transcript:
        (aud / "transcript").mkdir(parents=True, exist_ok=True)
        (aud / "transcript" / "transcript_segments.json").write_text(json.dumps([
            {"segment_id": 0, "start_time_sec": 325.4, "end_time_sec": 348.7,
             "text": "Normalization is the process of organizing data into tables."}]))


def seg(video="v", start=1.0, end=2.0, score=0.9, text="x", mods=None) -> Segment:
    return Segment(video, start, end, score, text, mods or [])


def result(segments=None, evidence=None, answer="an answer", confidence=0.8, insufficient=False) -> RAGResult:
    return RAGResult(answer=answer, segments=segments or [], evidence=evidence or [], confidence=confidence,
                     insufficient_evidence=insufficient, backend="fake")


class FakeBackend:
    """Scripted Phase 7 stand-in that records every request it receives."""
    name = "fake"
    is_mock = False

    def __init__(self, default: Optional[RAGResult] = None, script: Optional[list] = None):
        self.default, self.script, self.calls = default, list(script or []), []

    def _next(self, req: RAGRequest) -> RAGResult:
        self.calls.append(req)
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        if isinstance(self.default, Exception):
            raise self.default
        return self.default

    def answer(self, request):
        return self._next(request)

    def search(self, request):
        r = self._next(request)
        r.answer = None
        return r

    def status(self):
        return {"name": self.name, "mock": False, "available": True}

    def index_video(self, video_id):
        return True


class FakeStage(Stage):
    """Configurable stage for processing tests."""

    def __init__(self, name, required=False, fail=None, skip=None, done=False, write=None):
        self.name, self.required, self.fail, self._skip, self._done, self.write = name, required, fail, skip, done, write
        self.runs = 0

    def skip_reason(self, ctx):
        return self._skip

    def is_done(self, ctx):
        return self._done

    def run(self, ctx):
        self.runs += 1
        if self.fail:
            raise RuntimeError(self.fail)
        if self.write:
            self.write(ctx)
        return {"ok": True}