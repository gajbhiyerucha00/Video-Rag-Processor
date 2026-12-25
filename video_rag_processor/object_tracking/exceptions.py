"""Exception hierarchy for the object detection & tracking module."""


class ObjectTrackingError(Exception):
    """Base class for all errors raised by this module."""


class ConfigurationError(ObjectTrackingError):
    """Invalid configuration value (bad threshold, unknown class, CUDA unavailable, ...)."""


class InvalidVideoInputError(ObjectTrackingError):
    """The input video is missing, unreadable, corrupt or has unusable metadata."""


class ModelLoadError(ObjectTrackingError):
    """YOLO weights could not be found, downloaded or loaded."""


class InvalidFrameError(ObjectTrackingError):
    """A frame is empty or has an unexpected shape/type."""


class DetectionError(ObjectTrackingError):
    """YOLO inference failed on a frame."""


class TrackingError(ObjectTrackingError):
    """The tracker failed, or its dependencies are missing."""