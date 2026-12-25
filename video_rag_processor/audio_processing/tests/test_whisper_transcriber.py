import tempfile
import unittest
from pathlib import Path

from audio_processing.config import AudioProcessingConfig
from audio_processing.exceptions import TranscriptionError
from audio_processing.whisper_transcriber import WhisperTranscriber
from .helpers import FakeWhisperModel, ramp_wav, tone, write_wav

# Ground-truth speech on the AUDIO timeline (50 s). Every segment is shorter than the chunk overlap, so some chunk contains it whole.
TRUTH = [
    {"start": 1.0, "end": 5.0, "text": "Welcome to the lecture on databases."},
    {"start": 6.0, "end": 12.0, "text": "Today we cover normalization and keys."},
    {"start": 13.0, "end": 19.0, "text": "First normal form removes repeating groups."},
    {"start": 19.5, "end": 25.0, "text": "Second normal form removes partial dependencies."},
    {"start": 26.0, "end": 31.0, "text": "Third normal form removes transitive dependencies."},
    {"start": 33.0, "end": 38.0, "text": "Boyce Codd normal form is stricter."},
    {"start": 40.0, "end": 48.0, "text": "That concludes the lecture, thank you."},
]


class TranscriberTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.wav = ramp_wav(self.tmp / "a.wav", 50.0)

    def make(self, model, **cfg):
        cfg.setdefault("log_level", "ERROR")
        return WhisperTranscriber(AudioProcessingConfig(**cfg), model=model)

    def test_single_pass_basic_fields(self):
        m = FakeWhisperModel(TRUTH, 50.0)
        r = self.make(m, chunk_duration_sec=0).transcribe(self.wav)
        self.assertEqual(len(m.calls), 1)
        self.assertEqual(r["language"], "en")
        self.assertTrue(r["language_detected"])
        self.assertEqual(r["status"], "ok")
        self.assertEqual([s["id"] for s in r["segments"]], list(range(len(TRUTH))))
        self.assertEqual(r["segments"][0]["start"], 1.0)
        self.assertEqual(r["segments"][0]["avg_logprob"], -0.2)          # optional fields preserved
        self.assertNotIn("words", r["segments"][0])                      # nothing invented
        self.assertFalse(r["fp16"])                                       # CPU / injected model

    def test_chunked_matches_single_pass_no_dups_no_gaps(self):
        single = self.make(FakeWhisperModel(TRUTH, 50.0), chunk_duration_sec=0).transcribe(self.wav)
        m = FakeWhisperModel(TRUTH, 50.0)
        chunked = self.make(m, chunk_duration_sec=20.0, chunk_overlap_sec=6.0).transcribe(self.wav)
        self.assertGreater(len(m.calls), 2)
        self.assertEqual(chunked["chunking"]["num_chunks"], len(m.calls))
        key = lambda r: [(s["start"], s["end"], s["text"]) for s in r["segments"]]
        # The fake only emits segments fully inside a chunk, so one straddling a chunk edge is
        # found by the next chunk thanks to the overlap -> same result as a single pass.
        self.assertEqual(key(chunked), key(single))
        ts = [s["start"] for s in chunked["segments"]]
        self.assertEqual(ts, sorted(ts))
        self.assertEqual([s["id"] for s in chunked["segments"]], list(range(len(chunked["segments"]))))

    def test_language_detected_once_then_reused(self):
        m = FakeWhisperModel(TRUTH, 50.0, language="fr")
        r = self.make(m, chunk_duration_sec=20.0, chunk_overlap_sec=4.0).transcribe(self.wav)
        self.assertNotIn("language", m.calls[0])
        for call in m.calls[1:]:
            self.assertEqual(call["language"], "fr")
        self.assertEqual(r["language"], "fr")

    def test_manual_language_and_translate_task(self):
        m = FakeWhisperModel(TRUTH, 50.0)
        r = self.make(m, language="en", task="translate", chunk_duration_sec=0).transcribe(self.wav)
        self.assertEqual(m.calls[0]["language"], "en")
        self.assertEqual(m.calls[0]["task"], "translate")
        self.assertFalse(r["language_detected"])

    def test_offset_applied_to_video_timeline(self):
        r = self.make(FakeWhisperModel(TRUTH, 50.0), chunk_duration_sec=0).transcribe(self.wav, time_offset_sec=2.5)
        s = r["segments"][0]
        self.assertEqual((s["start"], s["end"]), (3.5, 7.5))
        self.assertEqual((s["audio_start"], s["audio_end"]), (1.0, 5.0))
        self.assertEqual(r["time_offset_sec"], 2.5)

    def test_offset_with_chunking_and_word_timestamps(self):
        m = FakeWhisperModel(TRUTH, 50.0)
        r = self.make(m, chunk_duration_sec=20.0, chunk_overlap_sec=6.0, word_timestamps=True).transcribe(self.wav, time_offset_sec=10.0)
        self.assertTrue(all(c["word_timestamps"] for c in m.calls))
        seg = r["segments"][3]                                  # "Second normal form ..." at audio 19.5-25
        self.assertEqual((seg["start"], seg["end"]), (29.5, 35.0))
        self.assertAlmostEqual(seg["words"][0]["start"], 29.5, places=2)
        self.assertAlmostEqual(seg["words"][-1]["end"], 35.0, places=2)

    def test_fp16_only_on_cuda(self):
        self.assertFalse(self.make(FakeWhisperModel([], 1), fp16=True, device="cpu").fp16)
        self.assertTrue(self.make(FakeWhisperModel([], 1), fp16=True, device="cuda").fp16)
        self.assertFalse(self.make(FakeWhisperModel([], 1), device="cpu").fp16)

    def test_empty_transcript_is_empty_status_not_error(self):
        r = self.make(FakeWhisperModel([], 50.0), chunk_duration_sec=0).transcribe(self.wav)
        self.assertEqual(r["status"], "empty")
        self.assertEqual(r["segments"], [])

    def test_model_failure_reports_chunk(self):
        m = FakeWhisperModel(TRUTH, 50.0, fail_on_call=1)
        with self.assertRaises(TranscriptionError) as cm:
            self.make(m, chunk_duration_sec=20.0, chunk_overlap_sec=4.0).transcribe(self.wav)
        self.assertIn("chunk 2/", str(cm.exception))

    def test_bad_inputs(self):
        t = self.make(FakeWhisperModel([], 1))
        with self.assertRaises(TranscriptionError):
            t.transcribe(self.tmp / "missing.wav")
        with self.assertRaises(TranscriptionError):
            t.transcribe(write_wav(self.tmp / "44.wav", tone(1.0, sr=44100), sr=44100))

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            WhisperTranscriber(AudioProcessingConfig(whisper_model="gigantic"))
        with self.assertRaises(ValueError):
            WhisperTranscriber(AudioProcessingConfig(chunk_duration_sec=10, chunk_overlap_sec=6))
        for size in ("tiny", "base", "small", "medium", "large"):
            AudioProcessingConfig(whisper_model=size).validate()

    def test_malformed_model_segments_skipped_not_invented(self):
        class Bad:
            def transcribe(self, audio, **kw):
                return {"language": "en", "segments": [{"id": 0, "start": "x", "end": 1, "text": "bad"},
                                                      {"id": 1, "start": 1.0, "end": 2.0, "text": "good"}]}
        r = self.make(Bad(), chunk_duration_sec=0).transcribe(self.wav)
        self.assertEqual([s["text"] for s in r["segments"]], ["good"])


if __name__ == "__main__":
    unittest.main()
