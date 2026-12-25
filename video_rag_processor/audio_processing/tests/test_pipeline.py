import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from audio_processing.audio_pipeline import AudioProcessingPipeline, STAGES, build_arg_parser, main
from audio_processing.config import AudioProcessingConfig
from audio_processing.embedding_generator import AudioEmbeddingGenerator
from audio_processing.exceptions import PipelineStageError
from audio_processing.text_embedder import TranscriptTextEmbedder
from audio_processing.utils import read_json, sanitize_filename
from audio_processing.whisper_transcriber import WhisperTranscriber
from .helpers import FFMPEG_AVAILABLE, FakeSTModel, make_video

SPEECH = [
    {"id": 0, "start": 0.2, "end": 2.0, "text": " Database normalization organizes data.", "avg_logprob": -0.1, "no_speech_prob": 0.01},
    {"id": 1, "start": 2.0, "end": 4.5, "text": " It removes redundancy and anomalies.", "avg_logprob": -0.2, "no_speech_prob": 0.02},
]


class ScriptedWhisper:
    def __init__(self, segments=SPEECH, fail=False, language="en"):
        self.segments, self.fail, self.language, self.calls = segments, fail, language, 0

    def transcribe(self, audio, **kw):
        self.calls += 1
        if self.fail:
            raise RuntimeError("whisper exploded")
        return {"language": self.language, "segments": [dict(s) for s in self.segments]}


@unittest.skipUnless(FFMPEG_AVAILABLE, "ffmpeg not installed")
class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.out = self.tmp / "audio_processed"

    def pipeline(self, whisper=None, st=None, **cfg):
        cfg.setdefault("log_level", "ERROR")
        config = AudioProcessingConfig(output_root=str(self.out), device="cpu", **cfg)
        tr = WhisperTranscriber(config, model=whisper or ScriptedWhisper())
        gen = AudioEmbeddingGenerator(config, TranscriptTextEmbedder(config, model=st or FakeSTModel()))
        return AudioProcessingPipeline(config, transcriber=tr, embedding_generator=gen), config

    def video(self, name="lecture one.mp4", **kw):
        return make_video(self.tmp / name, kw.pop("duration", 5), **kw)

    # ------------------------------------------------------------------ happy path
    def test_end_to_end(self):
        p, cfg = self.pipeline()
        s = p.process(str(self.video()))
        self.assertEqual(s["status"], "completed", s)
        self.assertEqual(s["video_name"], "lecture_one")
        self.assertEqual(s["detected_language"], "en")
        self.assertGreaterEqual(s["num_transcript_segments"], 1)
        self.assertEqual(s["num_embedded_segments"], s["num_transcript_segments"])
        self.assertEqual(s["embedding_dim"], 32)
        self.assertAlmostEqual(s["audio_duration_sec"], 5.0, delta=0.2)
        self.assertIsNone(s["failed_stage"])
        for f in (cfg.extracted_audio_path("lecture_one"), cfg.raw_transcript_path("lecture_one"),
                  cfg.cleaned_transcript_path("lecture_one"), cfg.segments_path("lecture_one"),
                  cfg.embeddings_path("lecture_one"), cfg.embedding_metadata_path("lecture_one"),
                  cfg.metadata_path("lecture_one")):
            self.assertTrue(f.exists(), f)
        arr = np.load(cfg.embeddings_path("lecture_one"))
        segs = read_json(cfg.segments_path("lecture_one"))["segments"]
        emb = read_json(cfg.embedding_metadata_path("lecture_one"))
        self.assertEqual(arr.shape[0], len(segs))
        self.assertEqual([r["transcript_text"] for r in emb["segments"]], [x["text"] for x in segs])
        raw = read_json(cfg.raw_transcript_path("lecture_one"))
        self.assertEqual(raw["segments"][0]["avg_logprob"], -0.1)       # whisper extras preserved
        meta = read_json(cfg.metadata_path("lecture_one"))
        self.assertEqual(meta["status"], "completed")
        self.assertEqual([meta["stages"][s]["status"] for s in STAGES], ["ok"] * len(STAGES))
        self.assertEqual(segs[0]["start_time_sec"], 0.2)

    def test_audio_offset_applied_to_timestamps(self):
        p, cfg = self.pipeline()
        s = p.process(str(self.video("off.mkv", audio_offset=1.5, duration=6)))
        self.assertEqual(s["status"], "completed", s)
        raw = read_json(cfg.raw_transcript_path("off"))
        self.assertAlmostEqual(raw["time_offset_sec"], 1.5, delta=0.1)
        self.assertAlmostEqual(raw["segments"][0]["start"], 0.2 + raw["time_offset_sec"], places=2)
        self.assertEqual(raw["segments"][0]["audio_start"], 0.2)

    def test_trimming_adds_to_offset(self):
        # 3 s of silence-like pad can't be produced by sine; verify wiring using a stub preprocessor result instead
        p, cfg = self.pipeline()

        class Trim:
            def process(self_, inp, out, stats=None):
                from audio_processing.audio_preprocessor import PreprocessResult
                return PreprocessResult(inp, inp, True, 0, 2.0, 0, 2.0, 5, 3, [])
        p.preprocessor = Trim()
        p.process(str(self.video("t.mp4")))
        raw = read_json(cfg.raw_transcript_path("t"))
        self.assertAlmostEqual(raw["time_offset_sec"], 2.0, delta=0.1)

    def test_visual_outputs_untouched_and_names_match(self):
        visual = self.tmp / "processed_videos" / "lecture_one"
        (visual / "frames").mkdir(parents=True)
        (visual / "metadata.json").write_text("{}")
        p, _ = self.pipeline()
        p.process(str(self.video()))
        self.assertEqual(sorted(x.name for x in visual.iterdir()), ["frames", "metadata.json"])
        try:
            from video_processor.utils import sanitize_filename as vp_sanitize
        except ImportError:
            self.skipTest("video_processor (cv2) not importable")
        for n in ("lecture one.mp4", "A b&c (1).mkv", "###.mp4", "ünï.mp4"):
            self.assertEqual(sanitize_filename(n), vp_sanitize(n))

    def test_models_reused_across_videos(self):
        w = ScriptedWhisper()
        p, _ = self.pipeline(whisper=w)
        t1 = p.transcriber
        p.process(str(self.video("a.mp4")))
        p.process(str(self.video("b.mp4")))
        self.assertIs(p.transcriber, t1)
        self.assertEqual(w.calls, 2)

    # ------------------------------------------------------------------ no-speech outcomes
    def test_no_audio_stream(self):
        w = ScriptedWhisper()
        p, cfg = self.pipeline(whisper=w)
        s = p.process(str(self.video("silentfilm.mp4", audio="none")))
        self.assertEqual((s["status"], s["no_speech_reason"]), ("completed_no_speech", "no_audio_stream"))
        self.assertEqual(w.calls, 0)
        meta = read_json(cfg.metadata_path("silentfilm"))
        self.assertEqual(meta["stages"]["audio_extraction"]["status"], "no_speech")
        self.assertEqual(meta["stages"]["transcription"]["status"], "skipped")
        self.assertFalse(cfg.embeddings_path("silentfilm").exists())

    def test_silent_audio(self):
        w = ScriptedWhisper()
        p, _ = self.pipeline(whisper=w)
        s = p.process(str(self.video("quiet.mp4", audio="silent")))
        self.assertEqual((s["status"], s["no_speech_reason"]), ("completed_no_speech", "silent_audio"))
        self.assertEqual(w.calls, 0)

    def test_empty_transcript(self):
        p, cfg = self.pipeline(whisper=ScriptedWhisper(segments=[]))
        s = p.process(str(self.video("mute.mp4")))
        self.assertEqual((s["status"], s["no_speech_reason"]), ("completed_no_speech", "empty_transcript"))
        self.assertTrue(cfg.raw_transcript_path("mute").exists())
        self.assertEqual(read_json(cfg.segments_path("mute"))["segments"], [])
        self.assertFalse(cfg.embeddings_path("mute").exists())

    def test_fail_on_no_speech(self):
        p, _ = self.pipeline(fail_on_no_speech=True)
        s = p.process(str(self.video("x.mp4", audio="none")))
        self.assertEqual(s["status"], "failed")

    # ------------------------------------------------------------------ failures
    def test_whisper_failure_reports_stage_and_keeps_audio(self):
        p, cfg = self.pipeline(whisper=ScriptedWhisper(fail=True))
        s = p.process(str(self.video("boom.mp4")))
        self.assertEqual(s["status"], "failed")
        self.assertEqual(s["failed_stage"], "transcription")
        self.assertIn("whisper exploded", s["error"])
        self.assertTrue(cfg.extracted_audio_path("boom").exists())            # earlier output preserved
        self.assertFalse(cfg.raw_transcript_path("boom").exists())
        meta = read_json(cfg.metadata_path("boom"))
        self.assertEqual(meta["stages"]["transcription"]["status"], "failed")
        self.assertEqual(meta["stages"]["transcript_cleaning"]["status"], "not_run")

    def test_embedding_failure_keeps_transcripts(self):
        class Boom(FakeSTModel):
            def encode(self, texts, **kw):
                raise RuntimeError("cuda out of memory")
        p, cfg = self.pipeline(st=Boom())
        s = p.process(str(self.video("emb.mp4")))
        self.assertEqual((s["status"], s["failed_stage"]), ("failed", "embedding_generation"))
        for f in (cfg.raw_transcript_path("emb"), cfg.cleaned_transcript_path("emb"), cfg.segments_path("emb")):
            self.assertTrue(f.exists())
        self.assertFalse(cfg.embeddings_path("emb").exists())

    def test_corrupted_video(self):
        bad = self.tmp / "bad.mp4"
        bad.write_bytes(b"not a video" * 50)
        p, _ = self.pipeline()
        s = p.process(str(bad))
        self.assertEqual((s["status"], s["failed_stage"]), ("failed", "video_validation"))

    def test_missing_video(self):
        p, _ = self.pipeline()
        s = p.process(str(self.tmp / "nope.mp4"))
        self.assertEqual((s["status"], s["failed_stage"]), ("failed", "video_validation"))

    def test_invalid_timestamps_from_whisper_are_dropped_not_fatal(self):
        segs = [{"id": 0, "start": 3.0, "end": 1.0, "text": "backwards"}] + SPEECH
        p, cfg = self.pipeline(whisper=ScriptedWhisper(segments=segs))
        s = p.process(str(self.video("ts.mp4")))
        self.assertEqual(s["status"], "completed")
        cleaned = read_json(cfg.cleaned_transcript_path("ts"))
        self.assertEqual(cleaned["num_dropped"], 1)
        self.assertTrue(cleaned["issues"])

    def test_raise_on_failure(self):
        p, _ = self.pipeline(raise_on_failure=True)
        with self.assertRaises(PipelineStageError) as cm:
            p.process(str(self.tmp / "nope.mp4"))
        self.assertEqual(cm.exception.stage, "video_validation")

    def test_rerun_clears_stale_outputs_after_failure(self):
        p, cfg = self.pipeline()
        v = str(self.video("re.mp4"))
        self.assertEqual(p.process(v)["status"], "completed")
        p2, _ = self.pipeline(whisper=ScriptedWhisper(fail=True))
        self.assertEqual(p2.process(v)["status"], "failed")
        self.assertFalse(cfg.embeddings_path("re").exists())     # stale embeddings from run 1 must not survive
        self.assertFalse(cfg.segments_path("re").exists())

    def test_no_overwrite_skips_completed(self):
        p, _ = self.pipeline()
        v = str(self.video("skip.mp4"))
        p.process(v)
        w = ScriptedWhisper()
        p2, _ = self.pipeline(whisper=w, overwrite=False)
        s = p2.process(v)
        self.assertTrue(s.get("skipped_existing"))
        self.assertEqual(w.calls, 0)


class CLITests(unittest.TestCase):
    def test_arg_parsing(self):
        a = build_arg_parser().parse_args(["--video", "a.mp4", "b.mp4", "--whisper-model", "small", "--language", "en",
                                           "--device", "cpu", "--embedding-model", "x/y", "--batch-size", "8",
                                           "--output-dir", "out", "--word-timestamps", "--trim-silence"])
        self.assertEqual((a.video, a.whisper_model, a.batch_size, a.output_dir), (["a.mp4", "b.mp4"], "small", 8, "out"))

    @unittest.skipUnless(FFMPEG_AVAILABLE, "ffmpeg not installed")
    def test_main_returns_nonzero_on_failure_and_writes_metadata(self):
        tmp = Path(tempfile.mkdtemp())
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["--video", str(tmp / "missing.mp4"), "--output-dir", str(tmp / "o"), "--log-level", "ERROR"])
        self.assertEqual(code, 1)
        out = buf.getvalue()                       # logs and the JSON summary share stdout; the summary starts at "{"
        self.assertEqual(json.loads(out[out.index("{\n"):])["failed_stage"], "video_validation")
        self.assertTrue((tmp / "o" / "missing" / "metadata.json").exists())

    def test_invalid_config_exit_code(self):
        self.assertEqual(main(["--video", "x.mp4", "--whisper-model", "gigantic"]), 2)


if __name__ == "__main__":
    unittest.main()
