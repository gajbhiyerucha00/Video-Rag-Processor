"""AudioProcessingPipeline: Video -> audio -> transcript -> segments -> text embeddings.

    python -m audio_processing.audio_pipeline --video path/to/video.mp4

Stages (each timed; the exact failing stage is reported and earlier outputs are kept):
    video_validation -> audio_extraction -> audio_validation -> audio_preprocessing ->
    transcription -> transcript_cleaning -> transcript_segmentation -> embedding_generation

Status values returned by `process()`:
    "completed"            all stages ran, embeddings saved
    "completed_no_speech"  nothing to index: no audio stream / silent audio / empty transcript
                           (`no_speech_reason` says which). Set `fail_on_no_speech=True` to treat as failure.
    "failed"               a stage raised; `failed_stage` and `error` say where and why.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .audio_extractor import AudioExtractor
from .audio_preprocessor import AudioPreprocessor
from .audio_validator import AudioValidator
from .config import AudioProcessingConfig
from .embedding_generator import AudioEmbeddingGenerator
from .exceptions import (AudioProcessingError, NoAudioStreamError, PipelineStageError, SilentAudioError)
from .text_embedder import TranscriptTextEmbedder
from .transcript_processor import TranscriptProcessor
from .transcript_segmenter import TranscriptSegmenter
from .utils import read_json, sanitize_filename, setup_logger, write_json_atomic
from .whisper_transcriber import WhisperTranscriber

STAGES = ["video_validation", "audio_extraction", "audio_validation", "audio_preprocessing", "transcription",
          "transcript_cleaning", "transcript_segmentation", "embedding_generation"]


class _NoSpeech(Exception):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


class AudioProcessingPipeline:
    def __init__(self, config: Optional[AudioProcessingConfig] = None, *, extractor=None, validator=None,
                 preprocessor=None, transcriber=None, cleaner=None, segmenter=None, embedding_generator=None):
        """Every component can be injected (tests, model reuse). Heavy models (Whisper, Sentence
        Transformers) are created lazily on first use and then reused for all later videos."""
        self.config = config or AudioProcessingConfig()
        self.config.validate()
        self.logger = setup_logger("AudioPipeline", self.config.log_level)
        self.extractor = extractor or AudioExtractor(self.config)
        self.validator = validator or AudioValidator(self.config)
        self.preprocessor = preprocessor or AudioPreprocessor(self.config)
        self._transcriber = transcriber
        self.cleaner = cleaner or TranscriptProcessor(self.config)
        self.segmenter = segmenter or TranscriptSegmenter(self.config)
        self._embedding_generator = embedding_generator

    @property
    def transcriber(self) -> WhisperTranscriber:
        if self._transcriber is None:
            self._transcriber = WhisperTranscriber(self.config)
        return self._transcriber

    @property
    def embedding_generator(self) -> AudioEmbeddingGenerator:
        if self._embedding_generator is None:
            self._embedding_generator = AudioEmbeddingGenerator(self.config, TranscriptTextEmbedder(self.config))
        return self._embedding_generator

    # ------------------------------------------------------------------ public
    def process(self, video_path: str) -> Dict[str, Any]:
        c = self.config
        t0 = time.time()
        video_name = sanitize_filename(Path(str(video_path)).name)
        out_dir = c.video_dir(video_name)

        if not c.overwrite and c.metadata_path(video_name).exists():
            try:
                prev = read_json(c.metadata_path(video_name))
                if prev.get("status", "").startswith("completed"):
                    self.logger.info("'%s' already processed; skipping (overwrite=False).", video_name)
                    return {**prev["summary"], "skipped_existing": True}
            except (OSError, ValueError, KeyError):
                pass
        self._clear_stale_outputs(video_name)

        st: Dict[str, Any] = {"video_name": video_name, "stages": {s: {"status": "not_run"} for s in STAGES},
                              "warnings": [], "status": "failed", "failed_stage": None, "error": None,
                              "no_speech_reason": None}
        stage = None
        try:
            stage = "video_validation"
            info = self._run(st, stage, lambda: self.extractor.inspect(video_path))
            st["media_info"] = info.to_dict()

            stage = "audio_extraction"
            ext = self._run(st, stage, lambda: self.extractor.extract(video_path, c.extracted_audio_path(video_name), info))
            st["audio_extraction"] = ext.to_dict()

            stage = "audio_validation"
            stats = self._run(st, stage, lambda: self.validator.validate(ext.audio_path))
            st["audio_stats"] = stats.to_dict()
            st["warnings"].extend(stats.warnings)

            stage = "audio_preprocessing"
            prep = self._run(st, stage, lambda: self.preprocessor.process(ext.audio_path, c.processed_audio_path(video_name), stats))
            st["audio_preprocessing"] = prep.to_dict()
            total_offset = ext.audio_start_offset_sec + prep.trim_offset_sec

            stage = "transcription"
            raw = self._run(st, stage, lambda: self._transcribe_and_save(video_name, prep.output_path, total_offset))
            st["transcription"] = {k: raw.get(k) for k in (
                "model", "task", "device", "fp16", "language", "language_detected", "word_timestamps",
                "audio_duration_sec", "time_offset_sec", "chunking", "processing_time_sec", "status")}

            stage = "transcript_cleaning"
            cleaned = self._run(st, stage, lambda: self._clean_and_save(video_name, raw))
            st["transcript_cleaning"] = {k: cleaned[k] for k in ("num_input_segments", "num_output_segments", "num_dropped", "issues")}

            stage = "transcript_segmentation"
            seg_doc = self._run(st, stage, lambda: self._segment_and_save(video_name, cleaned))
            st["transcript_segmentation"] = {k: seg_doc[k] for k in ("num_segments", "segmentation_config", "timestamp_precision_counts")}
            if not seg_doc["segments"]:
                raise _NoSpeech("empty_transcript", "Whisper produced no usable speech segments.")

            stage = "embedding_generation"
            emb = self._run(st, stage, lambda: self.embedding_generator.generate(video_name, seg_doc["segments"]))
            st["embedding_generation"] = {k: emb[k] for k in (
                "embedding_model", "model_type", "embedding_dim", "normalized", "num_embeddings",
                "num_skipped", "num_failed", "embeddings_file", "qdrant_collection")}
            st["status"] = "completed"
            if emb["num_failed"] or emb["num_skipped"]:
                st["warnings"].append(f"{emb['num_failed']} segment(s) failed and {emb['num_skipped']} were skipped during embedding.")
        except _NoSpeech as ns:
            self._mark_no_speech(st, stage, ns.reason, str(ns))
        except NoAudioStreamError as exc:      # raised inside the audio_extraction stage
            self._mark_no_speech(st, stage, "no_audio_stream", str(exc))
        except SilentAudioError as exc:
            self._mark_no_speech(st, stage, "silent_audio", str(exc))
        except Exception as exc:  # noqa: BLE001 - report the exact stage instead of crashing
            st["status"], st["failed_stage"], st["error"] = "failed", stage, f"{type(exc).__name__}: {exc}"
            self.logger.error("Stage '%s' failed for '%s': %s", stage, video_name, exc)
            if c.raise_on_failure:
                self._finalize(st, t0, out_dir)
                raise PipelineStageError(stage or "unknown", str(exc), exc) from exc

        if st["status"] == "completed_no_speech" and c.fail_on_no_speech:
            st["status"], st["failed_stage"], st["error"] = "failed", st["failed_stage"], f"No speech: {st['no_speech_reason']}"
        return self._finalize(st, t0, out_dir)

    # ------------------------------------------------------------------ stage helpers
    def _run(self, st: Dict[str, Any], name: str, fn):
        t = time.time()
        self.logger.info("[%s] started", name)
        try:
            result = fn()
        except Exception as exc:
            st["stages"][name] = {"status": "no_speech" if isinstance(exc, (NoAudioStreamError, SilentAudioError, _NoSpeech))
                                  else "failed", "time_sec": round(time.time() - t, 3),
                                  "error": f"{type(exc).__name__}: {exc}"}
            raise
        st["stages"][name] = {"status": "ok", "time_sec": round(time.time() - t, 3)}
        return result

    def _transcribe_and_save(self, video_name: str, audio_path: str, offset: float) -> dict:
        raw = self.transcriber.transcribe(audio_path, time_offset_sec=offset)
        raw = {"video_name": video_name, **raw}
        write_json_atomic(self.config.raw_transcript_path(video_name), raw)
        return raw

    def _clean_and_save(self, video_name: str, raw: dict) -> dict:
        cleaned = self.cleaner.clean(raw)
        write_json_atomic(self.config.cleaned_transcript_path(video_name), cleaned)
        return cleaned

    def _segment_and_save(self, video_name: str, cleaned: dict) -> dict:
        seg_doc = {"video_name": video_name, **self.segmenter.segment(cleaned)}
        write_json_atomic(self.config.segments_path(video_name), seg_doc)
        return seg_doc

    def _mark_no_speech(self, st, stage, reason, message) -> None:
        st["status"], st["no_speech_reason"], st["failed_stage"] = "completed_no_speech", reason, None
        st["no_speech_stage"] = stage
        st["warnings"].append(message)
        for s in STAGES[STAGES.index(stage) + 1:] if stage in STAGES else []:
            if st["stages"][s]["status"] == "not_run":
                st["stages"][s]["status"] = "skipped"
        self.logger.warning("No speech to index (%s): %s", reason, message)

    def _clear_stale_outputs(self, video_name: str) -> None:
        """Remove derived files of a previous run so a failed run can't leave stale downstream data."""
        c = self.config
        for p in (c.metadata_path(video_name), c.raw_transcript_path(video_name), c.cleaned_transcript_path(video_name),
                  c.segments_path(video_name), c.embeddings_path(video_name), c.embedding_metadata_path(video_name),
                  c.processed_audio_path(video_name)):
            try:
                p.unlink(missing_ok=True)
            except OSError as exc:
                self.logger.warning("Could not remove stale file %s: %s", p, exc)

    # ------------------------------------------------------------------ result
    def _finalize(self, st: Dict[str, Any], t0: float, out_dir: Path) -> Dict[str, Any]:
        c = self.config
        elapsed = round(time.time() - t0, 3)
        emb = st.get("embedding_generation", {})
        summary = {
            "video_name": st["video_name"], "status": st["status"], "failed_stage": st["failed_stage"],
            "error": st["error"], "no_speech_reason": st["no_speech_reason"],
            "audio_duration_sec": (st.get("audio_stats") or {}).get("duration_sec"),
            "detected_language": (st.get("transcription") or {}).get("language"),
            "num_transcript_segments": (st.get("transcript_segmentation") or {}).get("num_segments", 0),
            "num_embedded_segments": emb.get("num_embeddings", 0),
            "embedding_model": emb.get("embedding_model"), "embedding_dim": emb.get("embedding_dim"),
            "processing_time_sec": elapsed, "output_dir": str(out_dir), "warnings": st["warnings"],
        }
        meta = {
            "summary": summary, "status": st["status"], "failed_stage": st["failed_stage"], "error": st["error"],
            "no_speech_reason": st["no_speech_reason"], "stages": st["stages"],
            **{k: st[k] for k in ("media_info", "audio_extraction", "audio_stats", "audio_preprocessing", "transcription",
                                  "transcript_cleaning", "transcript_segmentation", "embedding_generation") if k in st},
            "timestamp_reference": ("All transcript/segment times are seconds on the VIDEO timeline (first video frame = 0), "
                                    "i.e. audio_time + audio_start_offset_sec + trim_offset_sec."),
            "visual_outputs_folder": str(Path("processed_videos") / st["video_name"]),
            "config": c.to_dict(), "processing_time_sec": elapsed,
        }
        try:
            write_json_atomic(c.metadata_path(st["video_name"]), meta)
        except OSError as exc:
            self.logger.error("Could not write metadata.json: %s", exc)
        self.logger.info("'%s': %s in %.2fs%s", st["video_name"], st["status"], elapsed,
                         f" (failed at {st['failed_stage']})" if st["failed_stage"] else "")
        return summary


# ---------------------------------------------------------------------------------------- CLI
def build_arg_parser() -> argparse.ArgumentParser:
    d = AudioProcessingConfig()
    p = argparse.ArgumentParser(prog="python -m audio_processing.audio_pipeline",
                                description="Video -> audio -> Whisper transcript -> segments -> text embeddings.")
    p.add_argument("--video", required=True, nargs="+", help="One or more video files.")
    p.add_argument("--output-dir", default=d.output_root, help="Output root (default: %(default)s).")
    p.add_argument("--whisper-model", default=d.whisper_model, help="tiny|base|small|medium|large (default: %(default)s).")
    p.add_argument("--language", default=None, help="Language code (e.g. en). Default: auto-detect.")
    p.add_argument("--task", choices=["transcribe", "translate"], default=d.task)
    p.add_argument("--word-timestamps", action="store_true", help="Use Whisper word-level timestamps.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default=d.device)
    p.add_argument("--fp16", choices=["auto", "on", "off"], default="auto", help="auto = only on CUDA.")
    p.add_argument("--embedding-model", default=d.text_embedding_model)
    p.add_argument("--batch-size", type=int, default=d.text_embedding_batch_size, help="Embedding batch size.")
    p.add_argument("--chunk-duration", type=float, default=d.chunk_duration_sec, help="Whisper chunk length in s (<=0 disables).")
    p.add_argument("--chunk-overlap", type=float, default=d.chunk_overlap_sec)
    p.add_argument("--trim-silence", action="store_true", help="Trim leading/trailing silence (timestamps stay correct).")
    p.add_argument("--audio-stream", type=int, default=None, help="Absolute ffprobe index of the audio stream to use.")
    p.add_argument("--max-words", type=int, default=d.max_words)
    p.add_argument("--max-duration", type=float, default=d.max_duration_sec)
    p.add_argument("--overlap-sentences", type=int, default=d.overlap_sentences)
    p.add_argument("--no-overwrite", action="store_true", help="Skip videos that already completed.")
    p.add_argument("--fail-on-no-speech", action="store_true")
    p.add_argument("--ffmpeg", default=d.ffmpeg_path)
    p.add_argument("--ffprobe", default=d.ffprobe_path)
    p.add_argument("--log-level", default=d.log_level, choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main(argv: Optional[List[str]] = None) -> int:
    a = build_arg_parser().parse_args(argv)
    cfg = AudioProcessingConfig(
        output_root=a.output_dir, whisper_model=a.whisper_model, language=a.language, task=a.task,
        word_timestamps=a.word_timestamps, device=a.device, fp16={"auto": None, "on": True, "off": False}[a.fp16],
        text_embedding_model=a.embedding_model, text_embedding_batch_size=a.batch_size,
        chunk_duration_sec=a.chunk_duration, chunk_overlap_sec=a.chunk_overlap, trim_silence=a.trim_silence,
        audio_stream_index=a.audio_stream, max_words=a.max_words, max_duration_sec=a.max_duration,
        overlap_sentences=a.overlap_sentences, overwrite=not a.no_overwrite, fail_on_no_speech=a.fail_on_no_speech,
        ffmpeg_path=a.ffmpeg, ffprobe_path=a.ffprobe, log_level=a.log_level)
    try:
        pipeline = AudioProcessingPipeline(cfg)
    except ValueError as exc:
        print(f"Invalid configuration: {exc}", file=sys.stderr)
        return 2
    exit_code = 0
    for video in a.video:               # one pipeline instance => models are loaded once and reused
        summary = pipeline.process(video)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if summary["status"] == "failed":
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
