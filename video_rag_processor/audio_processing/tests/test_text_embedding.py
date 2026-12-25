import tempfile
import unittest
from pathlib import Path

import numpy as np

from audio_processing.config import AudioProcessingConfig
from audio_processing.embedding_generator import AudioEmbeddingGenerator, build_qdrant_points
from audio_processing.exceptions import EmbeddingError
from audio_processing.text_embedder import TranscriptTextEmbedder
from audio_processing.utils import read_json
from .helpers import FakeSTModel


def segs(texts):
    return [{"segment_id": i, "start_time_sec": i * 10.0, "end_time_sec": i * 10.0 + 8, "start_timestamp": "x",
             "end_timestamp": "y", "text": t, "source_segment_ids": [i], "timestamp_precision": "segment"}
            for i, t in enumerate(texts)]


class EmbedderTests(unittest.TestCase):
    def make(self, **cfg):
        return TranscriptTextEmbedder(AudioProcessingConfig(log_level="ERROR", device="cpu", **cfg), model=FakeSTModel())

    def test_shapes_dtype_normalization(self):
        e = self.make()
        v = e.embed_text("database normalization")
        self.assertEqual((v.shape, v.dtype), ((32,), np.float32))
        b = e.embed_texts(["a b", "c d", "e f"])
        self.assertEqual(b.shape, (3, 32))
        self.assertTrue(np.allclose(np.linalg.norm(b, axis=1), 1.0, atol=1e-5))
        self.assertEqual(e.embedding_dim, 32)

    def test_unnormalized_when_configured(self):
        e = self.make(normalize_embeddings=False)
        self.assertGreater(np.linalg.norm(e.embed_text("a a a a")), 1.5)

    def test_batch_equals_single_and_query_in_same_space(self):
        e = self.make()
        b = e.embed_texts(["first text", "second text"])
        self.assertTrue(np.allclose(b[1], e.embed_text("second text")))
        self.assertTrue(np.allclose(e.embed_query("second text"), b[1]))

    def test_prefixes(self):
        e = self.make(query_prefix="query: ", document_prefix="passage: ")
        self.assertFalse(np.allclose(e.embed_query("hello"), e.embed_text("hello")))

    def test_empty_text_rejected(self):
        e = self.make()
        for bad in ("", "   ", None):
            with self.assertRaises(ValueError):
                e.embed_text(bad)
        with self.assertRaises(ValueError):
            e.embed_texts(["ok", " "])
        with self.assertRaises(ValueError):
            e.embed_query("")
        self.assertEqual(e.embed_texts([]).shape, (0, 32))

    def test_nan_detected(self):
        class NaNModel(FakeSTModel):
            def encode(self, texts, **kw):
                out = super().encode(texts); out[0, 0] = np.nan; return out
        e = TranscriptTextEmbedder(AudioProcessingConfig(log_level="ERROR"), model=NaNModel())
        with self.assertRaises(EmbeddingError):
            e.embed_text("x")

    def test_wrong_shape_detected(self):
        class Bad(FakeSTModel):
            def encode(self, texts, **kw):
                return np.zeros((1, 32), np.float32)
        e = TranscriptTextEmbedder(AudioProcessingConfig(log_level="ERROR"), model=Bad())
        with self.assertRaises(EmbeddingError):
            e.embed_texts(["a", "b"])

    def test_semantic_ranking_with_fake_model(self):
        e = self.make()
        docs = e.embed_texts(["normalization removes redundancy in database tables", "the weather is sunny today"])
        q = e.embed_query("database normalization")
        self.assertGreater(float(docs[0] @ q), float(docs[1] @ q))


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = AudioProcessingConfig(output_root=str(self.tmp), log_level="ERROR", device="cpu", text_embedding_batch_size=2)

    def gen(self, model=None):
        return AudioEmbeddingGenerator(self.cfg, TranscriptTextEmbedder(self.cfg, model=model or FakeSTModel()))

    def test_order_alignment_and_files(self):
        texts = [f"segment about topic {i}" for i in range(5)]
        meta = self.gen().generate("vid", segs(texts))
        arr = np.load(self.cfg.embeddings_path("vid"))
        self.assertEqual(arr.shape, (5, 32))
        self.assertEqual(arr.dtype, np.float32)
        saved = read_json(self.cfg.embedding_metadata_path("vid"))
        self.assertEqual(saved["num_embeddings"], 5)
        self.assertEqual(saved["embedding_dim"], 32)
        self.assertTrue(saved["normalized"])
        e = TranscriptTextEmbedder(self.cfg, model=FakeSTModel())
        for i, rec in enumerate(saved["segments"]):
            self.assertEqual(rec["embedding_index"], i)
            self.assertEqual(rec["transcript_text"], texts[i])
            self.assertTrue(np.allclose(arr[i], e.embed_text(texts[i])))        # row i == segment i
            self.assertEqual(rec["start_time_sec"], i * 10.0)
            self.assertEqual(rec["video_name"], "vid")
        self.assertEqual(meta["qdrant_collection"], "transcript_embeddings")

    def test_empty_text_segments_skipped_and_recorded(self):
        s = segs(["good one", "  ", "another good"])
        meta = self.gen().generate("vid", s)
        self.assertEqual(meta["num_embeddings"], 2)
        self.assertEqual(meta["skipped_segments"], [{"segment_id": 1, "reason": "empty text"}])
        self.assertEqual([r["segment_id"] for r in meta["segments"]], [0, 2])
        self.assertEqual(np.load(self.cfg.embeddings_path("vid")).shape[0], 2)

    def test_failed_segment_isolated(self):
        meta = self.gen(FakeSTModel(fail_on="POISON")).generate("vid", segs(["fine", "has POISON inside", "also fine", "ok"]))
        self.assertEqual(meta["num_embeddings"], 3)
        self.assertEqual([f["segment_id"] for f in meta["failed_segments"]], [1])
        self.assertEqual([r["segment_id"] for r in meta["segments"]], [0, 2, 3])

    def test_all_segments_failing_raises_instead_of_saving_empty_success(self):
        class Boom(FakeSTModel):
            def encode(self, texts, **kw):
                raise RuntimeError("model crashed")
        with self.assertRaises(EmbeddingError):
            self.gen(Boom()).generate("vid", segs(["a b", "c d"]))
        self.assertFalse(self.cfg.embeddings_path("vid").exists())

    def test_no_segments(self):
        meta = self.gen().generate("vid", [])
        self.assertEqual(np.load(self.cfg.embeddings_path("vid")).shape, (0, 32))
        self.assertEqual(meta["num_embeddings"], 0)

    def test_generate_for_video_reads_segments_file(self):
        from audio_processing.utils import write_json_atomic
        write_json_atomic(self.cfg.segments_path("vid"), {"segments": segs(["hello there world"])})
        self.assertEqual(self.gen().generate_for_video("vid")["num_embeddings"], 1)
        with self.assertRaises(FileNotFoundError):
            self.gen().generate_for_video("missing")

    def test_qdrant_points_payload_and_separate_ids(self):
        self.gen().generate("vid", segs(["alpha beta", "gamma delta"]))
        pts = build_qdrant_points(self.cfg.embeddings_path("vid"), self.cfg.embedding_metadata_path("vid"))
        self.assertEqual(len(pts), 2)
        self.assertEqual(set(pts[0]["payload"]), {"video_name", "segment_id", "start_time_sec", "end_time_sec",
                                                  "transcript_text", "embedding_model"})
        self.assertEqual(len({p["id"] for p in pts}), 2)
        self.assertEqual(pts[0]["vector"].shape, (32,))


if __name__ == "__main__":
    unittest.main()
