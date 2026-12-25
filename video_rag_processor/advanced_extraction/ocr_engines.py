"""Thin, lazily-imported wrappers around OCR backends (EasyOCR, PaddleOCR, Tesseract).

Used by both plate_ocr.py and lecture_ocr.py. Each pipeline does its own image
preprocessing and post-processing; this file only runs the engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .exceptions import OCREngineUnavailableError, OCRProcessingError
from .utils import BBox, get_logger

log = get_logger("ocr_engines")


@dataclass
class OCRLine:
    text: str
    confidence: float                 # 0-1
    bbox: BBox                        # x1, y1, x2, y2 in the image that was passed in


def _poly_to_box(poly) -> BBox:
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


class BaseOCREngine:
    name = "base"

    def read(self, image: np.ndarray, **kwargs) -> List[OCRLine]:
        raise NotImplementedError


class EasyOCREngine(BaseOCREngine):
    name = "easyocr"

    def __init__(self, languages: Sequence[str], gpu: bool):
        try:
            import easyocr
        except ImportError as exc:
            raise OCREngineUnavailableError("easyocr is not installed (pip install easyocr)") from exc
        try:
            self.reader = easyocr.Reader(list(languages), gpu=gpu, verbose=False)
        except Exception as exc:
            raise OCREngineUnavailableError(f"EasyOCR failed to initialise: {exc}") from exc

    def read(self, image, allowlist: Optional[str] = None, **kwargs) -> List[OCRLine]:
        try:
            res = self.reader.readtext(image, allowlist=allowlist, paragraph=False)
        except Exception as exc:
            raise OCRProcessingError(f"EasyOCR failed: {exc}") from exc
        return [OCRLine(str(t).strip(), float(c), _poly_to_box(b)) for b, t, c in res if str(t).strip()]


class PaddleOCREngine(BaseOCREngine):
    name = "paddleocr"

    def __init__(self, languages: Sequence[str], gpu: bool):
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise OCREngineUnavailableError("paddleocr is not installed") from exc
        lang = languages[0] if languages else "en"
        self._v3 = False
        try:                                   # PaddleOCR 2.x
            self.ocr = PaddleOCR(use_angle_cls=True, lang=lang, use_gpu=gpu, show_log=False)
        except (TypeError, ValueError):
            try:                               # PaddleOCR 3.x
                self.ocr = PaddleOCR(lang=lang, device="gpu" if gpu else "cpu",
                                     use_textline_orientation=True)
                self._v3 = True
            except Exception as exc:
                raise OCREngineUnavailableError(f"PaddleOCR failed to initialise: {exc}") from exc
        except Exception as exc:
            raise OCREngineUnavailableError(f"PaddleOCR failed to initialise: {exc}") from exc

    def read(self, image, **kwargs) -> List[OCRLine]:
        if image.ndim == 2:
            import cv2
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        try:
            result = self.ocr.predict(image) if self._v3 else self.ocr.ocr(image, cls=True)
        except Exception as exc:
            raise OCRProcessingError(f"PaddleOCR failed: {exc}") from exc
        lines: List[OCRLine] = []
        for item in result or []:
            if item is None:
                continue
            if hasattr(item, "get") and ("rec_texts" in item):          # 3.x
                polys = item.get("rec_polys") if item.get("rec_polys") is not None else item.get("dt_polys")
                for txt, sc, poly in zip(item["rec_texts"], item["rec_scores"], polys):
                    if str(txt).strip():
                        lines.append(OCRLine(str(txt).strip(), float(sc), _poly_to_box(poly)))
            else:                                                        # 2.x: list of [poly, (text, score)]
                for entry in item:
                    poly, (txt, sc) = entry[0], entry[1]
                    if str(txt).strip():
                        lines.append(OCRLine(str(txt).strip(), float(sc), _poly_to_box(poly)))
        return lines


class TesseractEngine(BaseOCREngine):
    name = "tesseract"
    _LANG = {"en": "eng", "hi": "hin", "mr": "mar", "fr": "fra", "de": "deu", "es": "spa"}

    def __init__(self, languages: Sequence[str], cmd: Optional[str] = None):
        try:
            import pytesseract
        except ImportError as exc:
            raise OCREngineUnavailableError("pytesseract is not installed") from exc
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        try:
            pytesseract.get_tesseract_version()
        except Exception as exc:
            raise OCREngineUnavailableError(
                "Tesseract binary not found. Install it and set lecture.tesseract_cmd "
                "(Windows default: C:\\Program Files\\Tesseract-OCR\\tesseract.exe)") from exc
        self.pt = pytesseract
        self.lang = "+".join(self._LANG.get(l, l) for l in (languages or ["en"]))

    def read(self, image, psm: int = 3, **kwargs) -> List[OCRLine]:
        try:
            d = self.pt.image_to_data(image, lang=self.lang, config=f"--psm {int(psm)}",
                                      output_type=self.pt.Output.DICT)
        except Exception as exc:
            raise OCRProcessingError(f"Tesseract failed: {exc}") from exc
        groups: Dict[Tuple[int, int, int], List[int]] = {}
        for i, txt in enumerate(d["text"]):
            try:
                conf = float(d["conf"][i])
            except (TypeError, ValueError):
                continue
            if conf < 0 or not str(txt).strip():
                continue
            groups.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(i)
        lines = []
        for idxs in groups.values():
            text = " ".join(str(d["text"][i]).strip() for i in idxs)
            conf = float(np.mean([float(d["conf"][i]) for i in idxs])) / 100.0
            x1 = min(d["left"][i] for i in idxs); y1 = min(d["top"][i] for i in idxs)
            x2 = max(d["left"][i] + d["width"][i] for i in idxs)
            y2 = max(d["top"][i] + d["height"][i] for i in idxs)
            lines.append(OCRLine(text, conf, (float(x1), float(y1), float(x2), float(y2))))
        return lines

    def detect_rotation(self, image) -> Optional[int]:
        try:
            osd = self.pt.image_to_osd(image, config="--psm 0 -c min_characters_to_try=20")
            for ln in osd.splitlines():
                if ln.lower().startswith("rotate:"):
                    return int(ln.split(":")[1])
        except Exception:
            return None
        return None


_CACHE: Dict[Tuple, BaseOCREngine] = {}


def create_engine(name: str, languages: Sequence[str], gpu: bool = False,
                  tesseract_cmd: Optional[str] = None,
                  order: Optional[Sequence[str]] = None) -> BaseOCREngine:
    """Create (and cache) an engine. name='auto' tries ``order`` until one works."""
    candidates = list(order or ["paddleocr", "tesseract", "easyocr"]) if name == "auto" else [name]
    errors = []
    for cand in candidates:
        key = (cand, tuple(languages), gpu, tesseract_cmd)
        if key in _CACHE:
            return _CACHE[key]
        try:
            if cand == "easyocr":
                eng: BaseOCREngine = EasyOCREngine(languages, gpu)
            elif cand == "paddleocr":
                eng = PaddleOCREngine(languages, gpu)
            elif cand == "tesseract":
                eng = TesseractEngine(languages, tesseract_cmd)
            else:
                raise OCREngineUnavailableError(f"unknown OCR engine '{cand}'")
        except OCREngineUnavailableError as exc:
            errors.append(f"{cand}: {exc}")
            log.info("OCR engine %s unavailable: %s", cand, exc)
            continue
        log.info("Using OCR engine: %s", cand)
        _CACHE[key] = eng
        return eng
    raise OCREngineUnavailableError("No OCR engine available -> " + " | ".join(errors))