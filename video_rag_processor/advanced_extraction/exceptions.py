"""Custom exceptions for the advanced extraction module."""


class ExtractionError(Exception):
    """Base class for all Phase 5 errors."""


class ConfigError(ExtractionError):
    """Invalid or inconsistent configuration."""


class TrackDataError(ExtractionError):
    """Tracking / detection input could not be read or understood."""


class VideoReadError(ExtractionError):
    """The video file could not be opened or a frame could not be read."""


class ModelLoadError(ExtractionError):
    """A detection model could not be loaded."""


class PlateModelNotFoundError(ModelLoadError):
    """No license-plate detection weights were configured or found."""


class OCREngineUnavailableError(ExtractionError):
    """No usable OCR backend is installed / configured."""


class OCRProcessingError(ExtractionError):
    """OCR failed on a specific image."""


class StorageError(ExtractionError):
    """Results could not be written to disk."""