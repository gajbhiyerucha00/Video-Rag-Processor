"""Integration tests with the REAL models. They skip automatically when the weights cannot be
loaded (offline / no download access). To use real speech set AUDIO_TEST_VIDEO=/path/to/speech.mp4."""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from audio_processing.config import AudioProcessingConfig
from .helpers import FFMPEG_AVAILABLE, make_video


def _load_whisper():
    try:
        import whisper
        return whisper.load_model("tiny", device="cpu")
    except Exception as exc:  # noqa: BLE001
        raise unittest.SkipTest(f"Whisper 'tiny' unavailable: {exc}")


class RealSentenceTransformerTest(unittest.TestCase):
    def test_minilm_dim_norm_and_ranking(self):
        try:
            from audio_processing.text_embedder import TranscriptTextEmbedder
            e = TranscriptTextEmbedder(AudioProcessingConfig(log_level="ERROR", device="cpu"))
            e.model  # force load
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"MiniLM unavailable: {exc}")
        docs = e.embed_texts(["Normalization removes redundancy from relational database tables.",
                              "The football match ended in a draw."])
        self.assertEqual(docs.shape, (2, 384))
        self.assertEqual(docs.dtype, np.float32)
        self.assertTrue(np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-4))
        q = e.embed_query("Where does the professor explain database normalization?")
        self.assertGreater(float(docs[0] @ q), float(docs[1] @ q))


@unittest.skipUnless(FFMPEG_AVAILABLE, "ffmpeg not installed")
class RealPipelineTest(unittest.TestCase):
    def test_full_pipeline_real_models(self):
        _load_whisper()
        from audio_processing.audio_pipeline import AudioProcessingPipeline
        tmp = Path(tempfile.mkdtemp())
        src = os.environ.get("AUDIO_TEST_VIDEO")
        video = Path(src) if src else make_video(tmp / "tone.mp4", 4)      # a tone: expect "no speech"-ish result
        cfg = AudioProcessingConfig(output_root=str(tmp / "out"), whisper_model="tiny", device="cpu", log_level="ERROR")
        s = AudioProcessingPipeline(cfg).process(str(video))
        self.assertIn(s["status"], ("completed", "completed_no_speech"), s)
        if src:
            self.assertEqual(s["status"], "completed", s)
            self.assertGreater(s["num_embedded_segments"], 0)
            self.assertEqual(s["embedding_dim"], 384)


if __name__ == "__main__":
    unittest.main()
