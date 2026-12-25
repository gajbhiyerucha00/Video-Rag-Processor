"""Command-line interface:  python -m object_tracking --video my_video.mp4"""
import argparse
import sys
from typing import List, Optional

from .config import DEFAULT_TARGET_CLASSES, SUPPORTED_TRACKERS, TrackingConfig
from .exceptions import ObjectTrackingError
from .processor import ObjectTrackingPipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m object_tracking",
        description="Detect (YOLO11) and track (ByteTrack/BoT-SORT) people and vehicles in a video.")
    p.add_argument("--video", required=True, help="Path to the input video (mp4/avi/mov/...).")
    p.add_argument("--model", default="yolo11n.pt", help="YOLO11 weights: official name (auto-download) or a file path.")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence needed to start a track.")
    p.add_argument("--low-conf", type=float, default=0.1,
                   help="Lower confidence still given to the tracker to keep existing tracks alive.")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold.")
    p.add_argument("--tracker", choices=SUPPORTED_TRACKERS, default="bytetrack")
    p.add_argument("--classes", nargs="+", default=list(DEFAULT_TARGET_CLASSES),
                   help="COCO class names to detect.")
    p.add_argument("--stride", type=int, default=1, help="Process every Nth frame (3 is ~3x faster).")
    p.add_argument("--imgsz", type=int, default=640, help="YOLO inference size.")
    p.add_argument("--track-buffer-sec", type=float, default=2.0, help="Seconds a lost track is kept alive.")
    p.add_argument("--min-track-length", type=int, default=1,
                   help="Drop tracks with fewer observations from the output.")
    p.add_argument("--output-root", default="processed_videos")
    p.add_argument("--annotate", action="store_true", help="Also save a video with boxes and track IDs drawn.")
    p.add_argument("--half", action="store_true", help="FP16 inference (CUDA only).")
    p.add_argument("--log-every", type=int, default=100, help="Log progress every N processed frames.")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = TrackingConfig(
            model_path=args.model, device=args.device, conf_threshold=args.conf,
            low_conf_threshold=min(args.low_conf, args.conf), iou_threshold=args.iou,
            tracker_type=args.tracker, target_classes=tuple(args.classes), frame_stride=args.stride,
            imgsz=args.imgsz, track_buffer_sec=args.track_buffer_sec, min_track_observations=args.min_track_length,
            output_root=args.output_root, save_annotated_video=args.annotate, half=args.half,
            log_every_n_frames=args.log_every, log_level=args.log_level,
        )
        result = ObjectTrackingPipeline(config).process(args.video)
    except ObjectTrackingError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    s = result["summary"]
    print("\n=== Object Tracking Summary ===")
    print(f"Video:               {result['video_metadata']['filename']}")
    print(f"Frames processed:    {s['frames_processed']} (skipped by stride: {s['frames_skipped_by_stride']}, failed: {s['frames_failed']})")
    print(f"Tracks:              {s['num_tracks']}  {s['tracks_by_class']}")
    print(f"Observations:        {s['total_observations']}")
    print(f"Processing time:     {s['processing_time_sec']}s ({s['processing_fps']} frames/s)")
    for name, location in result["output_files"].items():
        print(f"{name:<20} {location}")
    return 0


if __name__ == "__main__":
    sys.exit(main())