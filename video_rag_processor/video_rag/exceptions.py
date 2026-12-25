"""Exception hierarchy for the Video-RAG module."""


class VideoRAGError(Exception):
    """Base class for all errors raised by this module."""


class ConfigurationError(VideoRAGError):
    """Invalid configuration (bad value, unknown key, missing API key, ...)."""


class TimestampError(VideoRAGError):
    """A timestamp could not be parsed or is invalid."""


class RetrievalError(VideoRAGError):
    """A retriever failed, or no retrieval source is available."""


class LLMError(VideoRAGError):
    """The generative model request failed."""