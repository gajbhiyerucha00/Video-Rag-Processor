import tempfile
import unittest
from pathlib import Path

import numpy as np

from audio_processing.audio_extractor import AudioExtractor
from audio_processing.audio_preprocessor import AudioPreprocessor
from audio_processing.audio_validator import AudioValidator
from audio_processing.config import AudioProcessingConfig
from audio_processing.exceptions import (AudioExtractionError, AudioPreprocessingError, AudioValidationError,
                                         FFmpegNotFoundError, InvalidVideoError, NoAudioStreamError, SilentAudioError)
from audio_processing.utils import scan_wav, wav_info
from .helpers import FFMPEG_AVAILABLE, make_video, tone, write_wav


@unittest.skipUnless(FFMPEG_AVAILABLE, "ffmpeg not installed")
class ExtractorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = AudioProcessingConfig(output_root=str(self.tmp / "out"), log_level="ERROR")
        self.ex = AudioExtractor(self.cfg)

    def test_extracts_16k_mono_wav(self):
        v = make_video(self.tmp / "a.mp4", 3)
        r = self.ex.extract(v, self.tmp / "a.wav")
        sr, ch, sw, n = wav_info(r.audio_path)
        self.assertEqual((sr, ch, sw), (16000, 1, 2))
        self.assertAlmostEqual(r.duration_sec, 3.0, delta=0.15)
        self.assertEqual(r.num_audio_streams, 1)
        self.assertEqual(r.selected_stream.codec_name, "aac")
        self.assertAlmostEqual(r.audio_start_offset_sec, 0.0, delta=0.1)

    def test_filename_with_spaces_and_quotes_is_safe(self):
        v = make_video(self.tmp / "my video; echo 'x' $(id).mp4", 1.5)
        r = self.ex.extract(v, self.tmp / "o.wav")
        self.assertGreater(r.duration_sec, 1.0)

    def test_missing_video(self):
        with self.assertRaises(InvalidVideoError):
            self.ex.inspect(self.tmp / "nope.mp4")

    def test_empty_and_corrupted_video(self):
        empty = self.tmp / "empty.mp4"; empty.write_bytes(b"")
        with self.assertRaises(InvalidVideoError):
            self.ex.inspect(empty)
        bad = self.tmp / "bad.mp4"; bad.write_bytes(b"this is not a video" * 100)
        with self.assertRaises(InvalidVideoError):
            self.ex.inspect(bad)

    def test_video_without_audio(self):
        v = make_video(self.tmp / "noaudio.mp4", 2, audio="none")
        with self.assertRaises(NoAudioStreamError):
            self.ex.extract(v, self.tmp / "o.wav")

    def test_multiple_audio_streams_default_and_selection(self):
        v = make_video(self.tmp / "two.mkv", 2, two_audio=True)
        info = self.ex.inspect(v)
        self.assertEqual(len(info.audio_streams), 2)
        r = self.ex.extract(v, self.tmp / "o.wav", info)
        self.assertEqual(r.num_audio_streams, 2)
        second = info.audio_streams[1].index
        ex2 = AudioExtractor(AudioProcessingConfig(audio_stream_index=second, log_level="ERROR"))
        self.assertEqual(ex2.extract(v, self.tmp / "o2.wav", info).selected_stream.index, second)
        with self.assertRaises(NoAudioStreamError):
            AudioExtractor(AudioProcessingConfig(audio_stream_index=99, log_level="ERROR")).extract(v, self.tmp / "x.wav", info)

    def test_non_zero_audio_offset_is_detected(self):
        v = make_video(self.tmp / "off.mkv", 3, audio_offset=1.5)
        r = self.ex.extract(v, self.tmp / "o.wav")
        self.assertAlmostEqual(r.audio_start_offset_sec, 1.5, delta=0.1)

    def test_missing_ffmpeg(self):
        v = make_video(self.tmp / "a.mp4", 1)
        ex = AudioExtractor(AudioProcessingConfig(ffprobe_path="definitely-not-ffprobe", log_level="ERROR"))
        with self.assertRaises(FFmpegNotFoundError):
            ex.inspect(v)

    def test_timeout(self):
        v = make_video(self.tmp / "a.mp4", 1)
        info = self.ex.inspect(v)
        ex = AudioExtractor(AudioProcessingConfig(extraction_timeout_sec=1e-6, log_level="ERROR"))
        with self.assertRaises(AudioExtractionError):
            ex.extract(v, self.tmp / "o.wav", info)

    def test_no_overwrite_reuses_existing(self):
        v = make_video(self.tmp / "a.mp4", 1.5)
        out = self.tmp / "o.wav"
        self.ex.extract(v, out)
        ex2 = AudioExtractor(AudioProcessingConfig(overwrite=False, log_level="ERROR"))
        self.assertTrue(ex2.extract(v, out).reused_existing)


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.v = AudioValidator(AudioProcessingConfig(log_level="ERROR"))

    def test_normal_audio_stats(self):
        p = write_wav(self.tmp / "a.wav", tone(2.0, amp=0.5))
        s = self.v.validate(p)
        self.assertAlmostEqual(s.peak_amplitude, 0.5, places=2)
        self.assertAlmostEqual(s.rms, 0.5 / np.sqrt(2), places=2)
        self.assertAlmostEqual(s.duration_sec, 2.0, places=3)
        self.assertEqual(s.silence_ratio, 0.0)
        self.assertFalse(s.is_silent or s.is_low_volume)

    def test_silence_ratio(self):
        x = np.concatenate([tone(1.0), np.zeros(16000, np.float32)])
        s = self.v.analyze(write_wav(self.tmp / "h.wav", x))
        self.assertAlmostEqual(s.silence_ratio, 0.5, delta=0.03)

    def test_completely_silent_raises(self):
        p = write_wav(self.tmp / "s.wav", np.zeros(32000, np.float32))
        with self.assertRaises(SilentAudioError):
            self.v.validate(p)

    def test_low_volume_flagged(self):
        s = self.v.validate(write_wav(self.tmp / "l.wav", tone(2.0, amp=0.01)))
        self.assertTrue(s.is_low_volume)

    def test_wrong_sample_rate_and_too_short(self):
        with self.assertRaises(AudioValidationError):
            self.v.validate(write_wav(self.tmp / "44.wav", tone(1.0, sr=44100), sr=44100))
        with self.assertRaises(AudioValidationError):
            self.v.validate(write_wav(self.tmp / "short.wav", tone(0.1)))

    def test_corrupted_and_missing(self):
        bad = self.tmp / "bad.wav"; bad.write_bytes(b"RIFFxxxxWAVEgarbage")
        with self.assertRaises(AudioValidationError):
            self.v.validate(bad)
        with self.assertRaises(AudioValidationError):
            self.v.validate(self.tmp / "missing.wav")

    def test_clipping_detected(self):
        s = self.v.analyze(write_wav(self.tmp / "c.wav", np.ones(16000, np.float32)))
        self.assertGreater(s.clipping_ratio, 0.9)


class PreprocessorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def _prep(self, **kw):
        return AudioPreprocessor(AudioProcessingConfig(log_level="ERROR", **kw))

    def test_no_change_returns_original_path(self):
        p = write_wav(self.tmp / "a.wav", tone(2.0))
        r = self._prep().process(p, self.tmp / "o.wav")
        self.assertFalse(r.modified)
        self.assertEqual(r.output_path, str(p))
        self.assertFalse((self.tmp / "o.wav").exists())

    def test_low_volume_gain_and_original_untouched(self):
        p = write_wav(self.tmp / "a.wav", tone(2.0, amp=0.05))   # -26 dBFS -> needs +23 dB (< 24 dB cap)
        before = p.read_bytes()
        r = self._prep().process(p, self.tmp / "o.wav")
        self.assertTrue(r.modified)
        self.assertGreater(r.gain_db, 10)
        self.assertAlmostEqual(scan_wav(r.output_path).peak, 10 ** (-3 / 20), delta=0.02)
        self.assertEqual(p.read_bytes(), before)

    def test_gain_is_capped(self):
        p = write_wav(self.tmp / "a.wav", tone(2.0, amp=0.0006))
        r = self._prep(max_gain_db=10.0).process(p, self.tmp / "o.wav")
        self.assertAlmostEqual(r.gain_db, 10.0, places=2)

    def test_trim_edges_keeps_offset_and_internal_pause(self):
        sr = 16000
        x = np.concatenate([np.zeros(4 * sr), tone(2.0), np.zeros(3 * sr), tone(2.0), np.zeros(5 * sr)]).astype(np.float32)
        p = write_wav(self.tmp / "a.wav", x)
        r = self._prep(trim_silence=True).process(p, self.tmp / "o.wav")
        self.assertTrue(r.modified)
        self.assertAlmostEqual(r.trim_offset_sec, 3.5, delta=0.1)           # 4 s silence - 0.5 s padding
        self.assertAlmostEqual(r.output_duration_sec, 0.5 + 2 + 3 + 2 + 0.5, delta=0.15)   # pause kept
        y = scan_wav(r.output_path)
        self.assertGreater((y.window_rms < 1e-3).sum(), 80)                 # ~3 s internal pause survived

    def test_trim_disabled_by_default_and_small_trims_ignored(self):
        x = np.concatenate([np.zeros(8000), tone(2.0)]).astype(np.float32)
        p = write_wav(self.tmp / "a.wav", x)
        self.assertFalse(self._prep().process(p, self.tmp / "o.wav").modified)
        self.assertFalse(self._prep(trim_silence=True).process(p, self.tmp / "o2.wav").modified)

    def test_refuses_to_overwrite_input(self):
        p = write_wav(self.tmp / "a.wav", tone(1.0))
        with self.assertRaises(AudioPreprocessingError):
            self._prep().process(p, p)


if __name__ == "__main__":
    unittest.main()
