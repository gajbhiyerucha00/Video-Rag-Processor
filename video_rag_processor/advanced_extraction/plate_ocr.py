"""License-plate OCR: crop quality check, preprocessing, text reading, repeated-reading merge."""
from __future__ import annotations

import itertools
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import PlateConfig
from .ocr_engines import BaseOCREngine, OCRLine, create_engine
from .exceptions import OCRProcessingError
from .utils import edit_distance, get_logger, laplacian_sharpness

log = get_logger("plate_ocr")
ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_CONFUSABLE = {"O": "0", "0": "O", "I": "1", "1": "I", "S": "5", "5": "S",
               "B": "8", "8": "B", "Z": "2", "2": "Z", "G": "6", "6": "G", "Q": "0", "D": "0"}


# --------------------------------------------------------------------------- #
def normalize_plate_text(raw: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


def matches_patterns(text: str, patterns: Sequence[str]) -> bool:
    return any(re.fullmatch(p, text) for p in patterns)


def fix_with_patterns(text: str, patterns: Sequence[str], max_swaps: int = 2) -> str:
    """Try O/0, I/1, ... swaps (fewest first) until the text fits a configured pattern."""
    if not patterns or matches_patterns(text, patterns):
        return text
    pos = [i for i, ch in enumerate(text) if ch in _CONFUSABLE]
    for n in range(1, max_swaps + 1):
        for combo in itertools.combinations(pos, n):
            chars = list(text)
            for i in combo:
                chars[i] = _CONFUSABLE[chars[i]]
            cand = "".join(chars)
            if matches_patterns(cand, patterns):
                return cand
    return text


def assess_plate_quality(crop: np.ndarray, cfg: PlateConfig) -> Dict[str, Any]:
    h, w = crop.shape[:2]
    sharp = laplacian_sharpness(crop) if h > 2 and w > 2 else 0.0
    reasons = []
    if w < cfg.min_plate_width_px or h < cfg.min_plate_height_px:
        reasons.append("too_small")
    if sharp < cfg.min_sharpness:
        reasons.append("too_blurry")
    flags = ["blurry"] if cfg.min_sharpness <= sharp < cfg.blurry_sharpness else []
    return {"width": w, "height": h, "sharpness": sharp, "ok": not reasons,
            "reject_reasons": reasons, "flags": flags}


def preprocess_variants(crop: np.ndarray, cfg: PlateConfig) -> List[Tuple[str, np.ndarray]]:
    """Resize, denoise, enhance contrast, threshold. Returns [(name, image)]."""
    h, w = crop.shape[:2]
    scale = cfg.target_height / float(h)
    scale = min(scale, cfg.max_upscaled_width / float(w))
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=interp)
    big = cv2.copyMakeBorder(big, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY) if big.ndim == 3 else big
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    den = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    den_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(den)

    def majority_white(img):
        return cv2.bitwise_not(img) if img.mean() < 127 else img

    _, otsu = cv2.threshold(cv2.GaussianBlur(den_clahe, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
    blur = cv2.GaussianBlur(clahe, (0, 0), 2.0)
    sharpen = cv2.addWeighted(clahe, 1.8, blur, -0.8, 0)
    all_v = {"raw": big, "clahe": clahe, "denoise_clahe": den_clahe, "otsu": majority_white(otsu),
             "adaptive": majority_white(adaptive), "sharpen": sharpen}
    return [(n, all_v[n]) for n in cfg.variants if n in all_v]


# --------------------------------------------------------------------------- #
@dataclass
class PlateReading:
    text: str
    confidence: float
    raw_text: str
    variant: str
    pattern_match: bool
    candidates: List[Dict[str, Any]] = field(default_factory=list)


def combine_lines(lines: List[OCRLine]) -> Tuple[str, float]:
    """Join OCR boxes into plate text. Two-row plates are read top row first."""
    if not lines:
        return "", 0.0
    heights = [l.bbox[3] - l.bbox[1] for l in lines]
    row_tol = 0.6 * float(np.median(heights)) if heights else 0.0
    ordered = sorted(lines, key=lambda l: (l.bbox[1] + l.bbox[3]) / 2.0)
    rows: List[List[OCRLine]] = []
    for l in ordered:
        yc = (l.bbox[1] + l.bbox[3]) / 2.0
        if rows and abs(yc - np.mean([(r.bbox[1] + r.bbox[3]) / 2.0 for r in rows[-1]])) <= row_tol:
            rows[-1].append(l)
        else:
            rows.append([l])
    text, wsum, csum = "", 0, 0.0
    for row in rows:
        for l in sorted(row, key=lambda l: l.bbox[0]):
            n = max(1, len(normalize_plate_text(l.text)))
            text += l.text
            wsum += n
            csum += l.confidence * n
    return text, (csum / wsum if wsum else 0.0)


class PlateOCR:
    def __init__(self, cfg: PlateConfig, device: str = "cpu", engine: Optional[BaseOCREngine] = None):
        self.cfg = cfg
        gpu = device.startswith("cuda")
        order = ["easyocr", "paddleocr"] if cfg.ocr_engine == "auto" else None
        self.engine = engine or create_engine(cfg.ocr_engine, cfg.languages, gpu=gpu, order=order)

    def read(self, crop: np.ndarray) -> Optional[PlateReading]:
        """Run OCR over preprocessing variants and keep the best-scoring reading."""
        cfg = self.cfg
        best: Optional[PlateReading] = None
        best_score = -1.0
        cands: List[Dict[str, Any]] = []
        for name, img in preprocess_variants(crop, cfg):
            try:
                lines = self.engine.read(img, allowlist=ALLOWLIST)
            except OCRProcessingError as exc:
                log.debug("variant %s failed: %s", name, exc)
                continue
            raw, conf = combine_lines(lines)
            text = fix_with_patterns(normalize_plate_text(raw), cfg.plate_patterns, cfg.pattern_fix_max_swaps)
            if not (cfg.min_text_len <= len(text) <= cfg.max_text_len):
                cands.append({"variant": name, "text": text, "confidence": conf, "rejected": "length"})
                continue
            pat = matches_patterns(text, cfg.plate_patterns) if cfg.plate_patterns else False
            if cfg.require_pattern and cfg.plate_patterns and not pat:
                cands.append({"variant": name, "text": text, "confidence": conf, "rejected": "pattern"})
                continue
            mixed = any(c.isdigit() for c in text) and any(c.isalpha() for c in text)
            score = conf + (0.10 if pat else 0.0) + (0.05 if mixed else 0.0)
            cands.append({"variant": name, "text": text, "confidence": conf})
            if score > best_score:
                best_score = score
                best = PlateReading(text, float(min(1.0, conf)), raw, name, pat)
            if conf >= cfg.early_stop_confidence and (pat or not cfg.plate_patterns):
                break
        if best:
            best.candidates = cands
        return best


# --------------------------------------------------------------------------- #
@dataclass
class PlateObservation:
    frame: int
    timestamp: float
    text: str
    confidence: float
    plate_bbox: Tuple[float, float, float, float]
    vehicle_bbox: Optional[Tuple[float, float, float, float]]
    detection_confidence: float
    quality: Dict[str, Any]
    variant: str = ""
    crop: Optional[np.ndarray] = None

    def brief(self) -> Dict[str, Any]:
        return {"frame": self.frame, "timestamp": self.timestamp, "text": self.text,
                "confidence": self.confidence, "plate_bbox": list(self.plate_bbox),
                "variant": self.variant, "flags": self.quality.get("flags", [])}


@dataclass
class _Cluster:
    obs: List[PlateObservation] = field(default_factory=list)

    @property
    def weight(self) -> float:
        return sum(o.confidence for o in self.obs)

    def vote(self) -> str:
        lens = Counter()
        for o in self.obs:
            lens[len(o.text)] += o.confidence
        L = lens.most_common(1)[0][0]
        same = [o for o in self.obs if len(o.text) == L]
        chars = []
        for i in range(L):
            w: Dict[str, float] = defaultdict(float)
            for o in same:
                w[o.text[i]] += o.confidence
            chars.append(max(w.items(), key=lambda kv: kv[1])[0])
        return "".join(chars)


@dataclass
class PlateRecord:
    plate_id: str
    video_id: str
    track_id: Optional[int]
    vehicle_class: Optional[str]
    text: str
    confidence: float
    status: str                       # confirmed | low_confidence | unassociated
    associated: bool
    n_readings: int
    first_timestamp: float
    last_timestamp: float
    first_frame: int
    last_frame: int
    best_frame: int
    best_timestamp: float
    plate_bbox: List[float]
    vehicle_bbox: Optional[List[float]]
    pattern_match: bool
    observations: List[Dict[str, Any]]
    alternates: List[Dict[str, Any]]
    quality: Dict[str, Any]
    crop_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


class PlateAggregator:
    """Combines repeated readings of the same plate so each vehicle is stored once."""

    def __init__(self, cfg: PlateConfig, video_id: str = ""):
        self.cfg = cfg
        self.video_id = video_id
        self._clusters: Dict[Optional[int], List[_Cluster]] = defaultdict(list)
        self._vehicle_class: Dict[Optional[int], str] = {}
        self.dropped_low_confidence = 0

    def add(self, obs: PlateObservation, track_id: Optional[int], vehicle_class: Optional[str] = None) -> None:
        if obs.confidence < self.cfg.store_min_confidence:
            self.dropped_low_confidence += 1
            log.debug("dropped low-confidence reading %r (%.2f)", obs.text, obs.confidence)
            return
        if vehicle_class:
            self._vehicle_class[track_id] = vehicle_class
        for cl in self._clusters[track_id]:
            ref = cl.obs[0].text if len(cl.obs) == 1 else cl.vote()
            allowed = self.cfg.merge_edit_distance if min(len(ref), len(obs.text)) >= 6 else 0
            if edit_distance(ref, obs.text) <= allowed:
                cl.obs.append(obs)
                return
        self._clusters[track_id].append(_Cluster([obs]))

    def finalize(self) -> List[PlateRecord]:
        cfg = self.cfg
        records: List[PlateRecord] = []
        for tid, clusters in self._clusters.items():
            clusters = sorted(clusters, key=lambda c: c.weight, reverse=True)
            chosen = clusters if tid is None else clusters[:1]
            for ci, cl in enumerate(chosen):
                alternates = [] if tid is None else [
                    {"text": o.vote(), "confidence": float(np.mean([x.confidence for x in o.obs])),
                     "n_readings": len(o.obs)} for o in clusters[1:]]
                records.append(self._record(tid, cl, alternates, len(records) + 1))
        records.sort(key=lambda r: (r.first_timestamp, r.plate_id))
        for n, r in enumerate(records, 1):
            r.plate_id = f"{self.video_id or 'video'}_plate_{n:04d}"
        return records

    def _record(self, tid, cl: _Cluster, alternates, n) -> PlateRecord:
        cfg = self.cfg
        text = cl.vote()
        agree = [o for o in cl.obs if o.text == text] or cl.obs
        mean_conf = float(np.mean([o.confidence for o in agree]))
        agreement = len(agree) / len(cl.obs)
        conf = mean_conf * (0.7 + 0.3 * agreement)
        best = max(agree, key=lambda o: o.confidence * (1 + 0.1 * (o.quality.get("sharpness", 0) > cfg.blurry_sharpness)))
        times = sorted(cl.obs, key=lambda o: o.frame)
        if tid is None:
            status = "unassociated"
        elif conf >= cfg.accept_confidence and (len(cl.obs) >= cfg.min_readings_confirm or conf >= cfg.high_confidence):
            status = "confirmed"
        else:
            status = "low_confidence"
        if tid is None and conf < cfg.accept_confidence:
            status = "unassociated"
        top = sorted(cl.obs, key=lambda o: o.confidence, reverse=True)[:cfg.max_observations_kept]
        rec = PlateRecord(
            plate_id=f"tmp{n}", video_id=self.video_id, track_id=tid,
            vehicle_class=self._vehicle_class.get(tid), text=text, confidence=float(conf),
            status=status, associated=tid is not None, n_readings=len(cl.obs),
            first_timestamp=times[0].timestamp, last_timestamp=times[-1].timestamp,
            first_frame=times[0].frame, last_frame=times[-1].frame,
            best_frame=best.frame, best_timestamp=best.timestamp,
            plate_bbox=list(best.plate_bbox),
            vehicle_bbox=list(best.vehicle_bbox) if best.vehicle_bbox else None,
            pattern_match=matches_patterns(text, cfg.plate_patterns) if cfg.plate_patterns else False,
            observations=[o.brief() for o in top], alternates=alternates,
            quality={k: v for k, v in best.quality.items() if k != "ok"},
        )
        rec._best_crop = best.crop  # type: ignore[attr-defined]
        return rec