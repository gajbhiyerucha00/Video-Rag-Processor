"""Video-RAG (Phase 7): multimodal retrieval, temporal aggregation and timestamp-grounded answers."""
from .aggregation import TemporalAggregator, prepare_evidence
from .config import (LLMConfig, ModalityConfig, RAGConfig, SegmentConfig, SourceConfig, VisualConfig)
from .exceptions import (ConfigurationError, LLMError, RetrievalError, TimestampError, VideoRAGError)
from .generation import AnswerGenerator, FrameStore, build_prompt, parse_citations
from .llm import AnthropicClient, LLMClient, LLMRequest, LLMResponse, OpenAICompatibleClient, build_llm_client
from .models import Citation, Evidence, FrameRef, Modality, RAGAnswer, VideoSegment
from .pipeline import SegmentSearch, VideoRAGPipeline
from .retrievers import (EvidenceRetriever, JsonMapping, JsonTimelineRetriever, PayloadMapping, PayloadRetriever,
                         TrackingRetriever, VisualRetriever, calibrate)
from .routing import QueryRouter
from .timeline import TimelineAligner, VideoCatalog, parse_time

__all__ = [
    "VideoRAGPipeline", "SegmentSearch", "RAGConfig", "ModalityConfig", "SegmentConfig", "LLMConfig",
    "VisualConfig", "SourceConfig", "Evidence", "Modality", "VideoSegment", "FrameRef", "Citation", "RAGAnswer",
    "EvidenceRetriever", "VisualRetriever", "PayloadRetriever", "PayloadMapping", "JsonTimelineRetriever",
    "JsonMapping", "TrackingRetriever", "calibrate", "TemporalAggregator", "prepare_evidence", "TimelineAligner",
    "VideoCatalog", "parse_time", "QueryRouter", "AnswerGenerator", "FrameStore", "build_prompt",
    "parse_citations", "LLMClient", "LLMRequest", "LLMResponse", "AnthropicClient", "OpenAICompatibleClient",
    "build_llm_client", "VideoRAGError", "ConfigurationError", "TimestampError", "RetrievalError", "LLMError",
]