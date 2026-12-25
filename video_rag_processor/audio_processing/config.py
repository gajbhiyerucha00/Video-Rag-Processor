"""Configuration for the Audio Processing & Transcription module (Phase 3)."""
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

WHISPER_MODEL_SIZES = ("tiny", "base", "small", "medium", "large")
# Also accepted: English-only variants ("base.en"), "large-v1/v2/v3" and "turbo".
_EXTRA_WHISPER_MODELS = ("tiny.en", "base.en", "small.en", "medium.en",
                         "large-v1", "large-v2", "large-v3", "turbo")


@dataclass
class AudioProcessingConfig:
    # --- Output layout:  <output_root>/<video_name>/{audio,transcript,embeddings}/ + metadata.json
    output_root: str = "audio_processed"
    audio_subdir: str = "audio"
    transcript_subdir: str = "transcript"
    embeddings_subdir: str = "embeddings"
    extracted_audio_filename: str = "extracted_audio.wav"
    processed_audio_filename: str = "processed_audio.wav"      # only written if preprocessing changed something
    raw_transcript_filename: str = "raw_transcript.json"
    cleaned_transcript_filename: str = "cleaned_transcript.json"
    segments_filename: str = "transcript_segments.json"
    embeddings_filename: str = "transcript_embeddings.npy"
    embedding_metadata_filename: str = "transcript_embedding_metadata.json"
    metadata_filename: str = "metadata.json"
    overwrite: bool = True                       # False: skip videos whose metadata.json already says "completed"

    # --- FFmpeg
    ffmpeg_path: str = "ffmpeg"
    ffprobe_path: str = "ffprobe"
    extraction_timeout_sec: float = 3600.0
    probe_timeout_sec: float = 60.0
    audio_stream_index: Optional[int] = None     # absolute ffprobe stream index; None -> default/first audio stream
    sample_rate: int = 16000
    channels: int = 1

    # --- Audio validation
    min_audio_duration_sec: float = 0.5
    silence_window_sec: float = 0.03
    silence_threshold_dbfs: float = -45.0        # windows below this RMS count as silent
    silent_peak_threshold: float = 5e-4          # peak below this (~ -66 dBFS) => completely silent
    low_volume_peak_threshold: float = 0.1       # peak below this (~ -20 dBFS) => low volume

    # --- Audio preprocessing (never modifies the extracted file; writes processed_audio.wav)
    normalize_low_volume: bool = True
    target_peak_dbfs: float = -3.0
    max_gain_db: float = 24.0
    trim_silence: bool = False
    trim_threshold_dbfs: float = -50.0           # conservative: only clearly-silent edges are trimmed
    trim_padding_sec: float = 0.5                # kept on each side of the first/last active window
    trim_min_removed_sec: float = 1.0            # ignore trims smaller than this

    # --- Whisper
    whisper_model: str = "base"
    whisper_download_root: Optional[str] = None
    device: str = "auto"                         # "auto" | "cuda" | "cpu"
    fp16: Optional[bool] = None                  # None -> True only on CUDA
    language: Optional[str] = None               # None -> auto-detect (once, on the first chunk)
    task: str = "transcribe"                     # "transcribe" | "translate" (-> English)
    word_timestamps: bool = False
    initial_prompt: Optional[str] = None
    temperature: float = 0.0
    condition_on_previous_text: bool = True
    chunk_duration_sec: float = 600.0            # <= 0 disables chunking
    chunk_overlap_sec: float = 5.0

    # --- Transcript cleaning
    strict_transcript: bool = False              # True: invalid timestamps raise instead of being dropped/fixed
    drop_no_speech_prob_above: Optional[float] = None   # e.g. 0.9 to drop likely hallucinations; None = keep all
    timestamp_tolerance_sec: float = 0.05

    # --- Transcript segmentation
    max_words: int = 80
    max_chars: int = 600
    max_duration_sec: float = 30.0
    min_duration_sec: float = 4.0
    min_words: int = 8
    max_gap_sec: float = 5.0                     # never merge across a pause longer than this
    overlap_sentences: int = 0                   # sentences repeated at the start of the next chunk

    # --- Text embeddings (Sentence Transformers; NOT CLIP/SigLIP)
    text_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    text_embedding_model_type: str = "sentence-transformers"
    text_embedding_batch_size: int = 32
    normalize_embeddings: bool = True
    query_prefix: str = ""                       # for models such as e5/bge that need prefixes
    document_prefix: str = ""

    # --- Qdrant preparation (insertion itself belongs to the vector_store phase)
    transcript_collection_name: str = "transcript_embeddings"

    # --- Pipeline behaviour
    fail_on_no_speech: bool = False              # True: no audio / silence / empty transcript => status "failed"
    raise_on_failure: bool = False               # True: process() raises PipelineStageError instead of returning status "failed"
    log_level: str = "INFO"

    # ---- helpers
    def validate(self) -> None:
        if self.whisper_model not in WHISPER_MODEL_SIZES + _EXTRA_WHISPER_MODELS:
            raise ValueError(f"Unsupported whisper_model {self.whisper_model!r}; use one of "
                             f"{WHISPER_MODEL_SIZES} (or {_EXTRA_WHISPER_MODELS}).")
        if self.task not in ("transcribe", "translate"):
            raise ValueError(f"task must be 'transcribe' or 'translate', got {self.task!r}")
        if self.chunk_duration_sec > 0 and self.chunk_overlap_sec >= self.chunk_duration_sec / 2:
            raise ValueError("chunk_overlap_sec must be < chunk_duration_sec / 2.")
        if self.chunk_overlap_sec < 0:
            raise ValueError("chunk_overlap_sec must be >= 0.")
        if min(self.max_words, self.max_chars) < 1 or self.max_duration_sec <= 0:
            raise ValueError("max_words, max_chars and max_duration_sec must be positive.")
        if self.min_duration_sec > self.max_duration_sec or self.min_words > self.max_words:
            raise ValueError("min_duration_sec/min_words must not exceed their maximums.")
        if self.overlap_sentences < 0:
            raise ValueError("overlap_sentences must be >= 0.")
        if self.sample_rate <= 0 or self.channels < 1:
            raise ValueError("sample_rate and channels must be positive.")
        if self.text_embedding_batch_size < 1:
            raise ValueError("text_embedding_batch_size must be >= 1.")

    def to_dict(self) -> dict:
        return asdict(self)

    # ---- paths
    def video_dir(self, v: str) -> Path: return Path(self.output_root) / v
    def audio_dir(self, v: str) -> Path: return self.video_dir(v) / self.audio_subdir
    def transcript_dir(self, v: str) -> Path: return self.video_dir(v) / self.transcript_subdir
    def embeddings_dir(self, v: str) -> Path: return self.video_dir(v) / self.embeddings_subdir
    def extracted_audio_path(self, v: str) -> Path: return self.audio_dir(v) / self.extracted_audio_filename
    def processed_audio_path(self, v: str) -> Path: return self.audio_dir(v) / self.processed_audio_filename
    def raw_transcript_path(self, v: str) -> Path: return self.transcript_dir(v) / self.raw_transcript_filename
    def cleaned_transcript_path(self, v: str) -> Path: return self.transcript_dir(v) / self.cleaned_transcript_filename
    def segments_path(self, v: str) -> Path: return self.transcript_dir(v) / self.segments_filename
    def embeddings_path(self, v: str) -> Path: return self.embeddings_dir(v) / self.embeddings_filename
    def embedding_metadata_path(self, v: str) -> Path: return self.embeddings_dir(v) / self.embedding_metadata_filename
    def metadata_path(self, v: str) -> Path: return self.video_dir(v) / self.metadata_filename
