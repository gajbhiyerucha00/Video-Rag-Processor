"""Exceptions for the Phase 8 agent / API layer. Each carries the HTTP status the API should use."""
from typing import Any, Dict, Optional


class VideoAgentError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, *, status_code: Optional[int] = None, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}


class ConfigurationError(VideoAgentError):
    code = "configuration_error"


class InvalidUploadError(VideoAgentError):
    status_code = 400
    code = "invalid_upload"


class VideoNotFoundError(VideoAgentError):
    status_code = 404
    code = "video_not_found"


class VideoNotReadyError(VideoAgentError):
    status_code = 409
    code = "video_not_ready"


class BackendUnavailableError(VideoAgentError):
    status_code = 503
    code = "backend_unavailable"


class BackendError(VideoAgentError):
    status_code = 502
    code = "backend_error"


class ProcessingError(VideoAgentError):
    code = "processing_failed"


class StageError(ProcessingError):
    code = "stage_failed"


class LLMProviderError(VideoAgentError):
    status_code = 502
    code = "llm_provider_error"


class InvalidRequestError(VideoAgentError):
    status_code = 400
    code = "invalid_request"