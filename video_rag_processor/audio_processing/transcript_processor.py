"""Transcript cleaning: whitespace + validation only. Never rewrites, summarises or re-punctuates speech."""
import math
from typing import Any, Dict, List, Optional

from .config import AudioProcessingConfig
from .exceptions import TranscriptValidationError
from .utils import setup_logger


class TranscriptProcessor:
    def __init__(self, config: Optional[AudioProcessingConfig] = None):
        self.config = config or AudioProcessingConfig()
        self.logger = setup_logger("TranscriptProcessor", self.config.log_level)

    def clean(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """raw transcript dict -> cleaned transcript dict.

        Per segment: collapse whitespace, drop empties, validate timestamps (finite, end >= start,
        start >= 0), enforce chronological order. Original segment `id`s are preserved so
        `source_segment_ids` in later stages still refer to raw_transcript.json.
        In strict mode (`config.strict_transcript`) any invalid timestamp raises instead.
        """
        c = self.config
        issues: List[str] = []
        kept: List[dict] = []
        dropped = 0

        def problem(msg: str):
            if c.strict_transcript:
                raise TranscriptValidationError(msg)
            issues.append(msg)

        for pos, seg in enumerate(raw.get("segments") or []):
            sid = seg.get("id", pos)
            text = " ".join(str(seg.get("text", "")).split())
            if not text:
                dropped += 1
                continue
            thr = c.drop_no_speech_prob_above
            if thr is not None and (seg.get("no_speech_prob") or 0.0) > thr:
                issues.append(f"segment {sid}: dropped (no_speech_prob {seg['no_speech_prob']:.2f} > {thr}).")
                dropped += 1
                continue
            try:
                start, end = float(seg["start"]), float(seg["end"])
            except (KeyError, TypeError, ValueError):
                problem(f"segment {sid}: missing or non-numeric timestamps.")
                dropped += 1
                continue
            if not (math.isfinite(start) and math.isfinite(end)):
                problem(f"segment {sid}: non-finite timestamps.")
                dropped += 1
                continue
            if end < start - c.timestamp_tolerance_sec:
                problem(f"segment {sid}: end ({end}) before start ({start}).")
                dropped += 1
                continue
            if start < 0:
                problem(f"segment {sid}: start {start} < 0 (audio began before the first video frame); clamped to 0.")
                start = 0.0
                if end <= 0:
                    dropped += 1
                    continue
            out = {k: v for k, v in seg.items() if k not in ("text", "words", "start", "end")}
            out.update({"id": sid, "start": round(start, 3), "end": round(max(end, start), 3), "text": text})
            words = self._clean_words(seg.get("words"), start, end)
            if words:
                out["words"] = words
            kept.append(out)

        if any(kept[i]["start"] < kept[i - 1]["start"] - c.timestamp_tolerance_sec for i in range(1, len(kept))):
            problem("segments were not in chronological order; sorted by start time.")
            kept.sort(key=lambda s: (s["start"], s["end"]))
        overlaps = sum(1 for i in range(1, len(kept)) if kept[i]["start"] < kept[i - 1]["end"] - c.timestamp_tolerance_sec)
        if overlaps:
            issues.append(f"{overlaps} segment(s) overlap their predecessor (kept as-is).")
        for w in issues:
            self.logger.warning(w)

        cleaned = {k: v for k, v in raw.items() if k not in ("segments", "text")}
        cleaned.update({
            "num_input_segments": len(raw.get("segments") or []),
            "num_output_segments": len(kept),
            "num_dropped": dropped,
            "issues": issues,
            "text": " ".join(s["text"] for s in kept),
            "segments": kept,
        })
        cleaned["status"] = "ok" if kept else "empty"
        return cleaned

    @staticmethod
    def _clean_words(words, seg_start: float, seg_end: float) -> List[dict]:
        out = []
        for w in words or []:
            text = " ".join(str(w.get("word", "")).split())
            try:
                a, b = float(w["start"]), float(w["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if not text or not (math.isfinite(a) and math.isfinite(b)) or b < a:
                continue
            item = {"word": text, "start": round(max(0.0, a), 3), "end": round(max(0.0, b), 3)}
            if w.get("probability") is not None:
                item["probability"] = w["probability"]
            out.append(item)
        return out
