"""Offline tests for EmbeddingGenerator using a DummyEmbedder (no model download)."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Union

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embedding import EmbeddingConfig, EmbeddingGenerator
from embedding.embedding_model import BaseEmbedder
from embedding.utils import l2_normalize


class DummyEmbedder(BaseEmbedder):
    model_type = "dummy"

    def __init__(self, dim: int = 16):
        self._dim = dim

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return "dummy-test-model"

    def embed_images(self, images: List[Image.Image]) -> np.ndarray:
        vecs = [np.resize(np.asarray(im.resize((4, 4))).astype(np.float32).flatten(), self._dim) for im in images]
        return l2_normalize(np.stack(vecs))

    def embed_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        single = isinstance(texts, str)
        lst = [texts] if single else list(texts)
        vecs = [np.random.default_rng(len(t)).normal(size=self._dim).astype(np.float32) for t in lst]
        out = l2_normalize(np.stack(vecs))
        return out[0] if single else out


def make_fake_video_output(root: Path, name: str, n: int = 7):
    vdir = root / name
    fdir = vdir / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    entries = []
    for i in range(n):
        fn = f"frame_{i:07d}_t00-00-{i:02d}.jpg"
        Image.new("RGB", (64, 64), (i * 20 % 255, 50, 100)).save(fdir / fn)
        entries.append({"frame_filename": fn, "frame_index": i * 15, "timestamp_sec": float(i),
                        "timestamp": f"00:00:{i:02d}", "timestamp_precise": f"00:00:{i:02d}.000"})
    (fdir / "broken.jpg").write_bytes(b"not an image")
    entries.append({"frame_filename": "broken.jpg", "frame_index": 999, "timestamp_sec": 99.0,
                    "timestamp": "00:01:39", "timestamp_precise": "00:01:39.000"})
    (vdir / "metadata.json").write_text(json.dumps({"frames": entries}))


class TestEmbeddingGenerator(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp) / "processed_videos"
        make_fake_video_output(self.root, "vid")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _gen(self, batch_size=3):
        cfg = EmbeddingConfig(processed_videos_root=str(self.root), batch_size=batch_size)
        return EmbeddingGenerator(cfg, embedder=DummyEmbedder(16))

    def test_end_to_end(self):
        res = self._gen().generate_for_video("vid")
        self.assertEqual((res["num_frames_total"], res["num_embeddings"], res["num_skipped"]), (8, 7, 1))
        emb_path = Path(res["embeddings_file"])
        meta_path = emb_path.parent / "embedding_metadata.json"
        self.assertTrue(emb_path.exists() and meta_path.exists())
        vecs = np.load(emb_path)
        self.assertEqual(vecs.shape, (7, 16))
        np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
        meta = json.loads(meta_path.read_text())
        self.assertEqual(len(meta["frames"]), 7)
        for i, rec in enumerate(meta["frames"]):
            self.assertEqual(rec["embedding_index"], i)
        self.assertEqual(meta["frames"][3]["timestamp"], "00:00:03")
        self.assertEqual(meta["frames"][3]["timestamp_sec"], 3.0)
        self.assertEqual(meta["model_name"], "dummy-test-model")

    def test_text_embedding(self):
        v = self._gen().generate_text_embedding("a person standing near a whiteboard")
        self.assertEqual(v.shape, (16,))
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)

    def test_missing_metadata_raises(self):
        with self.assertRaises(FileNotFoundError):
            self._gen().generate_for_video("nope")


class BadCountEmbedder(DummyEmbedder):
    """Returns one vector too few -> must be caught, not silently mis-aligned."""

    def embed_images(self, images):
        return super().embed_images(images)[:-1]


class TestEmbeddingSafetyChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp) / "processed_videos"
        make_fake_video_output(self.root, "vid")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _gen(self, embedder):
        cfg = EmbeddingConfig(processed_videos_root=str(self.root), batch_size=3)
        return EmbeddingGenerator(cfg, embedder=embedder)

    def test_wrong_vector_count_raises(self):
        from embedding import EmbeddingValidationError
        with self.assertRaises(EmbeddingValidationError):
            self._gen(BadCountEmbedder(16)).generate_for_video("vid")

    def test_skipped_frames_and_versions_reported(self):
        res = self._gen(DummyEmbedder(16)).generate_for_video("vid")
        self.assertEqual(len(res["skipped_frames"]), 1)
        self.assertEqual(res["skipped_frames"][0]["frame_filename"], "broken.jpg")
        self.assertIn("numpy", res["library_versions"])
        emb_dir = Path(res["embeddings_file"]).parent
        self.assertEqual([p.name for p in emb_dir.glob("*.tmp*")], [])   # no temp files left behind

    def test_invalid_text_queries_raise(self):
        g = self._gen(DummyEmbedder(16))
        for bad in ("", "   ", [], ["ok", ""], None, 123):
            with self.assertRaises(ValueError):
                g.generate_text_embedding(bad)


class TestFeatureExtraction(unittest.TestCase):
    """transformers 4.x returns a tensor, 5.x an object with .pooler_output."""

    def test_handles_both_return_styles(self):
        from embedding.utils import extract_feature_tensor

        class FakeTensor:
            def detach(self):
                return self

        class FakeOutput:
            def __init__(self, t):
                self.pooler_output = t

        t = FakeTensor()
        self.assertIs(extract_feature_tensor(t), t)               # v4 style
        self.assertIs(extract_feature_tensor(FakeOutput(t)), t)   # v5 style
        with self.assertRaises(TypeError):
            extract_feature_tensor(object())


if __name__ == "__main__":
    unittest.main()
