"""
Temporal aggregation: aligned, de-duplicated evidence -> timestamped video segments.

    evidence --(align, filter, dedupe)--> --(pad, merge nearby/overlapping, cap length)--> segments
"""
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import ModalityConfig, SegmentConfig
from .models import Evidence, FrameRef, Modality, VideoSegment
from .timeline import TimelineAligner, VideoCatalog


def prepare_evidence(evidence: List[Evidence], aligner: TimelineAligner, catalog: VideoCatalog,
                     modalities: Dict[str, ModalityConfig]) -> List[Evidence]:
    """Put evidence on the shared timeline, drop weak and duplicate items, keep top_k per modality."""
    best: Dict[tuple, Evidence] = {}
    for ev in evidence:
        cfg = modalities[ev.modality.value]
        if not cfg.enabled or ev.relevance < cfg.min_relevance:
            continue
        aligned = aligner.align(ev, catalog.info(ev.video_id).duration_sec)
        if aligned is None:
            continue
        key = aligned.dedupe_key()
        if key not in best or aligned.relevance > best[key].relevance:
            best[key] = aligned
    per_modality: Dict[Modality, List[Evidence]] = defaultdict(list)
    for ev in best.values():
        per_modality[ev.modality].append(ev)
    kept: List[Evidence] = []
    for modality, items in per_modality.items():
        items.sort(key=lambda e: (-e.relevance, e.start_sec))
        kept.extend(items[: modalities[modality.value].top_k])
    return kept


@dataclass
class _Cluster:
    start: float
    end: float
    items: List[Evidence] = field(default_factory=list)


class TemporalAggregator:
    """
    Builds segments per video:
      1. each evidence item becomes an interval: its own span plus per-modality padding (context);
      2. intervals closer than `merge_gap_sec` (or overlapping) merge, but never beyond `max_segment_sec`;
      3. segments shorter than `min_segment_sec` are widened; everything is clamped to the video length;
      4. a segment's score combines its modalities with a noisy-OR, so agreement between modalities
         (frame + transcript + on-screen text) raises it while one strong source still scores well.
    """

    def __init__(self, segment: SegmentConfig, modalities: Dict[str, ModalityConfig]):
        self.cfg, self.modalities = segment, modalities

    def aggregate(self, evidence: List[Evidence], catalog: VideoCatalog,
                  weights: Dict[Modality, float]) -> List[VideoSegment]:
        by_video: Dict[str, List[Evidence]] = defaultdict(list)
        for ev in evidence:
            by_video[ev.video_id].append(ev)
        segments: List[VideoSegment] = []
        for video, items in sorted(by_video.items()):
            segments.extend(self._segment_video(video, items, catalog.info(video).duration_sec, weights))
        return sorted(segments, key=lambda s: (-s.score, s.video_id, s.start_sec))

    # ------------------------------------------------------------------ #
    def _segment_video(self, video: str, items: List[Evidence], duration: Optional[float],
                       weights: Dict[Modality, float]) -> List[VideoSegment]:
        cfg = self.cfg
        intervals = []
        for ev in items:
            pad = self.modalities[ev.modality.value]
            start = max(0.0, ev.start_sec - pad.pad_before_sec)
            end = ev.end_sec + pad.pad_after_sec
            if end - start > cfg.max_segment_sec:          # a very long span (e.g. a 2-minute track) is capped
                end = start + cfg.max_segment_sec
            if duration is not None:
                end = min(end, duration)
                start = min(start, end)
            intervals.append((start, end, ev))
        intervals.sort(key=lambda x: (x[0], x[1]))

        clusters: List[_Cluster] = []
        for start, end, ev in intervals:
            cur = clusters[-1] if clusters else None
            if cur and start - cur.end <= cfg.merge_gap_sec and max(cur.end, end) - cur.start <= cfg.max_segment_sec:
                cur.end = max(cur.end, end)
                cur.items.append(ev)
            else:
                clusters.append(_Cluster(start, end, [ev]))

        segments = [self._to_segment(video, c, duration, weights) for c in clusters]
        self._remove_overlaps(segments)
        return segments

    def _to_segment(self, video: str, c: _Cluster, duration: Optional[float],
                    weights: Dict[Modality, float]) -> VideoSegment:
        start, end, min_len = c.start, c.end, self.cfg.min_segment_sec
        if end - start < min_len:                          # widen very short matches around their middle
            mid = (start + end) / 2
            start, end = mid - min_len / 2, mid + min_len / 2
            if start < 0:
                start, end = 0.0, end - start
            if duration is not None and end > duration:
                start, end = max(0.0, start - (end - duration)), duration
        return VideoSegment(video_id=video, start_sec=start, end_sec=end, score=self._score(c.items, weights),
                            evidence=sorted(c.items, key=lambda e: (e.start_sec, e.modality.value)),
                            frames=self._pick_frames(c.items))

    @staticmethod
    def _score(items: List[Evidence], weights: Dict[Modality, float]) -> float:
        best: Dict[Modality, float] = {}
        for ev in items:
            best[ev.modality] = max(best.get(ev.modality, 0.0), ev.relevance)
        top = max(weights.values(), default=1.0) or 1.0
        miss = 1.0
        for modality, relevance in best.items():
            miss *= 1.0 - min(1.0, relevance * weights.get(modality, 1.0) / top)
        return 1.0 - miss

    def _pick_frames(self, items: List[Evidence]) -> List[FrameRef]:
        frames: Dict[str, FrameRef] = {}
        for ev in sorted(items, key=lambda e: -e.relevance):
            if ev.frame_filename and ev.frame_filename not in frames:
                frames[ev.frame_filename] = FrameRef(ev.video_id, ev.frame_filename, ev.frame_index,
                                                     ev.start_sec, ev.relevance)
        chosen = list(frames.values())[: self.cfg.max_frames_per_segment]
        return sorted(chosen, key=lambda f: f.timestamp_sec)

    @staticmethod
    def _remove_overlaps(segments: List[VideoSegment]) -> None:
        """When a long event was split at the length cap, keep neighbours from overlapping."""
        segments.sort(key=lambda s: s.start_sec)
        for prev, cur in zip(segments, segments[1:]):
            if cur.start_sec < prev.end_sec:
                first_evidence = min(e.start_sec for e in cur.evidence)
                cur.start_sec = min(prev.end_sec, first_evidence)