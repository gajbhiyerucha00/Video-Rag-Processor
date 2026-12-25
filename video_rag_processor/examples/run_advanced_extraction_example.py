"""Example: run Phase 5 on a CCTV clip and on a lecture video.

Run from the project root:   uv run python examples/run_advanced_extraction_example.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advanced_extraction import AdvancedExtractionPipeline, PipelineConfig

# ----- CCTV video: events + license plates (needs the Phase-4 tracks file) ---------
cfg = PipelineConfig(mode="cctv")
cfg.plates.model_path = "models/license_plate_yolo.pt"      # your plate-detection weights
pipeline = AdvancedExtractionPipeline(cfg)
res = pipeline.process_video(
    "videos/traffic.mp4",
    tracks_path="tracking_output/traffic_tracks.json",        # Phase-4 output
)
print(res.summary["counts"])
for e in res.events[:10]:
    print(f"{e.event_type:18s} track={e.track_id:<4d} {e.object_class:10s} "
          f"{e.start_time:7.2f}s -> {e.end_time:7.2f}s  frames {e.start_frame}-{e.end_frame}")

# ----- Lecture video: slide / whiteboard text only -------------------------------
cfg = PipelineConfig(mode="lecture")
cfg.lecture.sample_interval_s = 2.0
res = AdvancedExtractionPipeline(cfg).process_video("videos/lecture.mp4")
for seg in res.lecture_segments[:5]:
    d = seg.to_dict()
    print(f"[{d['start_time']:.1f}s-{d['end_time']:.1f}s] conf={d['mean_confidence']:.2f}\n{d['text']}\n")