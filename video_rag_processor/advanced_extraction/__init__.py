"""Phase 5 - Advanced Event and Information Extraction.

Heavy dependencies (ultralytics, easyocr, paddleocr, pytesseract) are imported
lazily, so importing this package is cheap.
"""
from .config import PipelineConfig
from .exceptions import (ConfigError, ExtractionError, ModelLoadError, OCREngineUnavailableError,
                         OCRProcessingError, PlateModelNotFoundError, StorageError, TrackDataError,
                         VideoReadError)

__all__ = ["PipelineConfig", "AdvancedExtractionPipeline", "ExtractionError", "ConfigError",
           "TrackDataError", "VideoReadError", "ModelLoadError", "PlateModelNotFoundError",
           "OCREngineUnavailableError", "OCRProcessingError", "StorageError"]


def __getattr__(name):
    if name == "AdvancedExtractionPipeline":
        from .processor import AdvancedExtractionPipeline
        return AdvancedExtractionPipeline
    raise AttributeError(name)