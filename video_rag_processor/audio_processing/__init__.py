"""Phase 3: audio extraction, Whisper transcription, transcript segmentation and text embeddings.

Light-weight modules are imported eagerly; classes that pull in torch / whisper /
sentence-transformers are resolved lazily so `import audio_processing` stays cheap and
`python -m audio_processing.audio_pipeline` runs without import warnings.
"""
from .config import AudioProcessingConfig
from .exceptions import (AudioProcessingError, FFmpegNotFoundError, InvalidVideoError, NoAudioStreamError,
                         AudioExtractionError, AudioValidationError, SilentAudioError, AudioPreprocessingError,
                         TranscriptionError, TranscriptValidationError, SegmentationError, EmbeddingError,
                         PipelineStageError)
from .audio_extractor import AudioExtractor
from .audio_validator import AudioValidator
from .audio_preprocessor import AudioPreprocessor
from .transcript_processor import TranscriptProcessor
from .transcript_segmenter import TranscriptSegmenter

_LAZY = {
    "WhisperTranscriber": ".whisper_transcriber",
    "TranscriptTextEmbedder": ".text_embedder",
    "AudioEmbeddingGenerator": ".embedding_generator",
    "build_qdrant_points": ".embedding_generator",
    "AudioProcessingPipeline": ".audio_pipeline",
}


def __getattr__(name):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["AudioProcessingConfig", "AudioExtractor", "AudioValidator", "AudioPreprocessor",
           "TranscriptProcessor", "TranscriptSegmenter", *_LAZY, "AudioProcessingError", "FFmpegNotFoundError",
           "InvalidVideoError", "NoAudioStreamError", "AudioExtractionError", "AudioValidationError",
           "SilentAudioError", "AudioPreprocessingError", "TranscriptionError", "TranscriptValidationError",
           "SegmentationError", "EmbeddingError", "PipelineStageError"]
