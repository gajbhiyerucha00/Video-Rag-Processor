"""Which processed data exists for a video (decides which tools the agent may use). Pure file checks."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Set

from .config import PathsConfig


def _summary_counts(adv: Path) -> Dict[str, Any]:
    p = adv / "extraction_summary.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("counts", {}) if p.exists() else {}
    except (OSError, ValueError):
        return {}


def artifact_paths(video_id: str, paths: PathsConfig) -> Dict[str, Path]:
    proc, aud, adv = paths.resolve("processed_root") / video_id, paths.resolve("audio_root") / video_id, \
        paths.resolve("advanced_root") / video_id
    return {
        "frames": proc / "metadata.json",
        "embeddings": proc / "embeddings" / "embeddings.npy",
        "transcript": aud / "transcript" / "transcript_segments.json",
        "tracks": proc / "tracking" / "trajectories.json",
        "events": adv / "events.json",
        "plates": adv / "plates.json",
        "lecture_text": adv / "lecture_text.json",
        "search_records": adv / "search_records.jsonl",
        "extraction_summary": adv / "extraction_summary.json",
    }


def detect_artifacts(video_id: str, paths: PathsConfig) -> Set[str]:
    """Names of the data sets that exist for ``video_id``. Plates / lecture text count only when non-empty."""
    p = artifact_paths(video_id, paths)
    have = {k for k, v in p.items() if v.exists()}
    counts = _summary_counts(p["extraction_summary"].parent)
    if "plates" in have and counts.get("plates", 1) == 0:
        have.discard("plates")
    if "lecture_text" in have and counts.get("lecture_segments", 1) == 0:
        have.discard("lecture_text")
    return have