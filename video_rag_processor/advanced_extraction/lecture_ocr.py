"""Lecture slide / whiteboard text extraction.

Frames are sampled (and skipped when the picture has not changed), preprocessed
for the content type, OCR'd, cleaned, de-duplicated across frames and grouped into
text segments (one slide / one stretch of board) with real timestamps and frame numbers.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import LectureConfig
from .exceptions import ExtractionError, OCRProcessingError
from .ocr_engines import BaseOCREngine, OCRLine, TesseractEngine, create_engine
from .utils import BBox, VideoReader, get_logger

log = get_logger("lecture_ocr")


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def guess_content_mode(bgr: np.ndarray) -> str:
    """Heuristic only: bright, low-saturation, mostly uniform frame with sparse strokes => whiteboard."""
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (320, max(1, int(320 * h / w))))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((9, 9), np.uint8)), 21)
    norm = cv2.divide(gray, bg, scale=255)
    ink = float((norm < 170).mean())
    bright_low_sat = float(np.median(gray)) > 150 and float(hsv[..., 1].mean()) < 45
    return "whiteboard" if (bright_low_sat and ink < 0.04) else "slide"


def _rotate(img: np.ndarray, deg: int) -> np.ndarray:
    return {90: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), 180: cv2.rotate(img, cv2.ROTATE_180),
            270: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)}.get(deg % 360, img)


def _deskew(img: np.ndarray, cfg: LectureConfig) -> np.ndarray:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    pts = cv2.findNonZero(th)
    if pts is None or len(pts) < 200:
        return img
    angle = cv2.minAreaRect(pts)[-1]
    angle = angle - 90 if angle > 45 else angle
    if abs(angle) < cfg.min_deskew_deg or abs(angle) > cfg.max_deskew_deg:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def preprocess_for_ocr(bgr: np.ndarray, mode: str, cfg: LectureConfig, grayscale_engine: bool = False
                       ) -> Tuple[np.ndarray, float]:
    """Resize (long side within [min,max]), fix lighting/contrast for the content type.
    Returns (image, scale) where scale maps OCR coordinates back to the (rotated) input."""
    h, w = bgr.shape[:2]
    long_side = max(h, w)
    target = min(max(long_side, cfg.min_long_side), cfg.max_long_side)
    scale = target / float(long_side)
    img = cv2.resize(bgr, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA) if abs(scale - 1) > 1e-3 else bgr.copy()
    if cfg.deskew:
        img = _deskew(img, cfg)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if mode == "whiteboard":
        k = max(15, (min(img.shape[:2]) // 20) | 1)
        bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        bg = cv2.GaussianBlur(bg, (0, 0), k / 3.0)
        flat = cv2.divide(gray, np.maximum(bg, 1), scale=255)         # remove uneven lighting
        flat = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(flat)
        blur = cv2.GaussianBlur(flat, (0, 0), 1.5)
        out = cv2.addWeighted(flat, 1.6, blur, -0.6, 0)
        return (out if grayscale_engine else cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)), scale
    # slide
    if grayscale_engine:
        g = cv2.fastNlMeansDenoising(gray, None, 5, 7, 21)
        if g.mean() < 110:                                             # light text on dark slide
            g = cv2.bitwise_not(g)
        return g, scale
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), scale


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def normalize_line(text: str) -> str:
    t = re.sub(r"\s+", " ", text.lower()).strip()
    return re.sub(r"^[\W_]+|[\W_]+$", "", t)


def clean_lines(lines: List[OCRLine], cfg: LectureConfig) -> Tuple[List[OCRLine], int]:
    """Drop OCR noise. Returns (kept, n_dropped)."""
    kept, dropped = [], 0
    for l in lines:
        text = re.sub(r"\s+", " ", l.text).strip()
        alnum = sum(c.isalnum() for c in text)
        ok = (l.confidence >= cfg.min_line_confidence and len(text) >= cfg.min_line_chars
              and alnum > 0 and (1 - alnum / max(1, len(text.replace(" ", "")))) <= cfg.max_nonalnum_ratio
              and not (cfg.drop_single_chars and alnum <= 1))
        if ok:
            kept.append(OCRLine(text, l.confidence, l.bbox))
        else:
            dropped += 1
    return kept, dropped


def sort_reading_order(lines: List[OCRLine]) -> List[OCRLine]:
    if not lines:
        return lines
    med_h = float(np.median([l.bbox[3] - l.bbox[1] for l in lines])) or 1.0
    ordered = sorted(lines, key=lambda l: (l.bbox[1] + l.bbox[3]) / 2.0)
    rows: List[List[OCRLine]] = []
    for l in ordered:
        yc = (l.bbox[1] + l.bbox[3]) / 2.0
        if rows and abs(yc - float(np.mean([(r.bbox[1] + r.bbox[3]) / 2.0 for r in rows[-1]]))) <= 0.6 * med_h:
            rows[-1].append(l)
        else:
            rows.append([l])
    return [l for row in rows for l in sorted(row, key=lambda l: l.bbox[0])]


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass
class FrameOCR:
    frame: int
    timestamp: float
    content_mode: str
    engine: str
    rotation: int
    lines: List[Dict[str, Any]]
    n_dropped_lines: int
    mean_confidence: Optional[float]
    segment_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class _LineAgg:
    text: str
    key: str
    confidence: float
    bbox: BBox
    first_frame: int
    last_frame: int
    first_time: float
    last_time: float
    n_seen: int = 1


@dataclass
class LectureSegment:
    segment_id: str
    start_frame: int
    start_time: float
    end_frame: int
    end_time: float
    content_mode: str
    engine: str
    lines: Dict[str, _LineAgg] = field(default_factory=dict)
    ocr_frames: List[Dict[str, Any]] = field(default_factory=list)
    last_keys: List[str] = field(default_factory=list)
    bbox_space: str = "original"

    def text_lines(self) -> List[_LineAgg]:
        return sorted(self.lines.values(), key=lambda a: (round((a.bbox[1] + a.bbox[3]) / 2 / 10), a.bbox[0], a.first_frame))

    def to_dict(self) -> Dict[str, Any]:
        ls = self.text_lines()
        return {
            "segment_id": self.segment_id, "start_time": self.start_time, "end_time": self.end_time,
            "duration": self.end_time - self.start_time,
            "start_frame": self.start_frame, "end_frame": self.end_frame,
            "content_mode": self.content_mode, "engine": self.engine,
            "text": "\n".join(a.text for a in ls),
            "mean_confidence": float(np.mean([a.confidence for a in ls])) if ls else None,
            "n_lines": len(ls), "n_frames_ocr": len(self.ocr_frames), "bbox_space": self.bbox_space,
            "lines": [{"text": a.text, "confidence": a.confidence, "bbox": list(a.bbox),
                       "first_frame": a.first_frame, "last_frame": a.last_frame,
                       "first_time": a.first_time, "last_time": a.last_time, "n_seen": a.n_seen} for a in ls],
            "ocr_frames": self.ocr_frames,
        }


def _match_key(key: str, pool: List[str], thr: float) -> Optional[str]:
    if key in pool:
        return key
    best, best_r = None, thr
    for k in pool:
        if abs(len(k) - len(key)) > max(3, 0.3 * len(key)):
            continue
        r = difflib.SequenceMatcher(None, key, k).ratio()
        if r >= best_r:
            best, best_r = k, r
    return best


class LectureSegmenter:
    """Merges per-frame OCR into segments: removes repeats, keeps the best reading of each line,
    follows slides that build up or boards that fill up, starts a new segment on a real change."""

    def __init__(self, cfg: LectureConfig, video_id: str = ""):
        self.cfg = cfg
        self.video_id = video_id
        self.segments: List[LectureSegment] = []
        self.current: Optional[LectureSegment] = None

    def _same(self, prev_keys: List[str], new_keys: List[str]) -> bool:
        if not prev_keys or not new_keys:
            return False
        matched = sum(1 for k in new_keys if _match_key(k, prev_keys, self.cfg.line_similarity))
        union = len(prev_keys) + len(new_keys) - matched
        jac = matched / union if union else 0.0
        cont = matched / min(len(prev_keys), len(new_keys))
        return jac >= self.cfg.segment_similarity or (cont >= self.cfg.segment_containment and min(len(prev_keys), len(new_keys)) >= 2)

    def extend(self, frame: int, t: float) -> None:
        """Picture unchanged: same segment lasts until this frame (no OCR needed)."""
        if self.current and t - self.current.end_time <= self.cfg.max_segment_gap_s:
            self.current.end_frame, self.current.end_time = frame, t

    def add(self, frame: int, t: float, lines: List[OCRLine], mode: str, engine: str, rotation: int = 0
            ) -> Optional[str]:
        if not lines:
            return self.current.segment_id if self.current else None   # blank frame: do not break the segment
        keys = [normalize_line(l.text) for l in lines]
        cur = self.current
        if not (cur and t - cur.end_time <= self.cfg.max_segment_gap_s and self._same(cur.last_keys, keys)):
            cur = LectureSegment(f"{self.video_id or 'video'}_seg_{len(self.segments) + 1:04d}", frame, t, frame, t,
                                 mode, engine, bbox_space="original" if rotation == 0 else "rotated")
            self.segments.append(cur)
            self.current = cur
        cur.end_frame, cur.end_time = frame, t
        for l, k in zip(lines, keys):
            m = _match_key(k, list(cur.lines), self.cfg.line_similarity)
            if m is None:
                cur.lines[k] = _LineAgg(l.text, k, l.confidence, l.bbox, frame, frame, t, t)
            else:
                a = cur.lines[m]
                a.n_seen += 1
                a.last_frame, a.last_time = frame, t
                if l.confidence > a.confidence:
                    a.text, a.confidence, a.bbox = l.text, l.confidence, l.bbox
        cur.last_keys = keys
        cur.ocr_frames.append({"frame": frame, "timestamp": t})
        return cur.segment_id


# --------------------------------------------------------------------------- #
@dataclass
class LectureResult:
    frames: List[FrameOCR] = field(default_factory=list)
    segments: List[LectureSegment] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    skipped: List[Dict[str, Any]] = field(default_factory=list)


class LectureOCR:
    def __init__(self, cfg: LectureConfig, device: str = "cpu", engine: Optional[BaseOCREngine] = None):
        self.cfg = cfg
        self._osd = None
        self.engine = engine or create_engine(cfg.engine, cfg.languages, gpu=device.startswith("cuda"),
                                              tesseract_cmd=cfg.tesseract_cmd, order=cfg.engine_order)

    # ---- frame selection ------------------------------------------------ #
    def _candidates(self, reader: VideoReader):
        cfg = self.cfg
        if cfg.keyframes_file:
            try:
                data = json.loads(Path(cfg.keyframes_file).read_text(encoding="utf-8"))
                items = data.get("keyframes", data) if isinstance(data, dict) else data
                frames = sorted({int(k["frame_index"] if isinstance(k, dict) and "frame_index" in k else
                                     k.get("frame", k.get("frame_number")) if isinstance(k, dict) else k) for k in items})
            except Exception as exc:
                log.warning("Cannot use keyframes_file (%s); falling back to interval sampling", exc)
            else:
                for f in frames:
                    img = reader.read_frame(f)
                    if img is not None:
                        yield f, img
                return
        step = max(1, int(round(cfg.sample_interval_s * reader.fps)))
        start = int(cfg.start_s * reader.fps)
        end = int(cfg.end_s * reader.fps) if cfg.end_s else None
        yield from reader.iter_sampled(step, start, end)

    @staticmethod
    def _signature(bgr: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (160, max(1, int(160 * g.shape[0] / g.shape[1]))), interpolation=cv2.INTER_AREA).astype(np.float32)

    # ---- main ------------------------------------------------------------ #
    def process_video(self, reader: VideoReader, video_id: str) -> LectureResult:
        cfg = self.cfg
        out = LectureResult()
        seg = LectureSegmenter(cfg, video_id)
        stats = {"candidates": 0, "ocr_frames": 0, "skipped_unchanged": 0, "blank_frames": 0, "ocr_errors": 0,
                 "lines_dropped_as_noise": 0}
        last_sig: Optional[np.ndarray] = None
        last_ocr_t = -1e9
        for frame_idx, img in self._candidates(reader):
            t = frame_idx / reader.fps
            stats["candidates"] += 1
            if cfg.max_frames and stats["ocr_frames"] >= cfg.max_frames:
                break
            sig = self._signature(img)
            if cfg.use_scene_change and last_sig is not None and sig.shape == last_sig.shape:
                change = float(np.abs(sig - last_sig).mean() / 255.0)
                if change < cfg.scene_change_threshold and (t - last_ocr_t) < cfg.max_unchanged_interval_s:
                    stats["skipped_unchanged"] += 1
                    seg.extend(frame_idx, t)
                    continue
            last_sig = sig
            last_ocr_t = t
            try:
                rec = self._ocr_frame(img, frame_idx, t, stats)
            except ExtractionError as exc:
                stats["ocr_errors"] += 1
                out.skipped.append({"frame": frame_idx, "reason": str(exc)})
                log.warning("Lecture OCR failed on frame %d: %s", frame_idx, exc)
                continue
            lines, fo = rec
            stats["ocr_frames"] += 1
            if not lines:
                stats["blank_frames"] += 1
                out.skipped.append({"frame": frame_idx, "reason": "no readable text after cleaning"})
            fo.segment_id = seg.add(frame_idx, t, lines, fo.content_mode, fo.engine, fo.rotation)
            out.frames.append(fo)
        out.segments = seg.segments
        out.stats = {**stats, "segments": len(seg.segments)}
        log.info("Lecture OCR: %s", out.stats)
        return out

    def _ocr_frame(self, img: np.ndarray, frame_idx: int, t: float, stats) -> Tuple[List[OCRLine], FrameOCR]:
        cfg = self.cfg
        rotation = cfg.rotate_degrees
        if cfg.auto_orientation:
            try:
                if self._osd is None:
                    self._osd = self.engine if isinstance(self.engine, TesseractEngine) else \
                        TesseractEngine(cfg.languages, cfg.tesseract_cmd)
                r = self._osd.detect_rotation(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
                if r:
                    rotation = r
            except Exception as exc:           # OSD is optional; keep the configured rotation
                log.debug("orientation detection unavailable: %s", exc)
        work = _rotate(img, rotation) if rotation else img
        mode = cfg.content_mode if cfg.content_mode != "auto" else guess_content_mode(work)
        gray_engine = isinstance(self.engine, TesseractEngine)
        proc, scale = preprocess_for_ocr(work, mode, cfg, grayscale_engine=gray_engine)
        psm = cfg.tesseract_psm_whiteboard if mode == "whiteboard" else cfg.tesseract_psm_slide
        raw = self.engine.read(proc, psm=psm)
        raw = [OCRLine(l.text, l.confidence, tuple(v / scale for v in l.bbox)) for l in raw]
        kept, dropped = clean_lines(raw, cfg)
        kept = sort_reading_order(kept)
        stats["lines_dropped_as_noise"] += dropped
        fo = FrameOCR(frame_idx, t, mode, self.engine.name, rotation,
                      [{"text": l.text, "confidence": l.confidence, "bbox": list(l.bbox)} for l in kept],
                      dropped, float(np.mean([l.confidence for l in kept])) if kept else None)
        return kept, fo