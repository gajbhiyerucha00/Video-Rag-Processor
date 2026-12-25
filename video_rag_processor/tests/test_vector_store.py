"""Offline tests for the Qdrant module (in-memory mode, synthetic embeddings)."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vector_store import (VectorStoreConfig, VideoIndexer, VideoSearcher, QdrantStore,
                          QdrantStoreError, IndexingValidationError)
from vector_store.utils import l2_normalize

MODEL_A = "test/model-a"
MODEL_B = "test/model-b"


def make_fake_embedding_output(root: Path, video: str, n: int, dim: int = 16, seed: int = 0,
                               model_name: str = MODEL_A):
    d = root / video / "embeddings"
    d.mkdir(parents=True, exist_ok=True)
    vecs = l2_normalize(np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32))
    np.save(d / "embeddings.npy", vecs)
    frames = [{"frame_filename": f"frame_{i:07d}.jpg", "frame_index": i * 15, "timestamp_sec": float(i),
               "timestamp": f"00:00:{i:02d}", "embedding_index": i} for i in range(n)]
    (d / "embedding_metadata.json").write_text(json.dumps(
        {"model_name": model_name, "embedding_dim": dim, "frames": frames}))
    return vecs, frames


class TestVectorStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp) / "pv"
        self.cfg = VectorStoreConfig(qdrant_mode="memory", processed_videos_root=str(self.root),
                                     collection_name="t")
        self.store = QdrantStore(self.cfg)   # shared: ":memory:" is per-client
        self.col_a = self.cfg.collection_for(MODEL_A)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _indexer(self):
        return VideoIndexer(self.cfg, store=self.store)

    def _searcher(self, model=MODEL_A):
        return VideoSearcher(model, self.cfg, store=self.store)

    # ---- core behaviour ----
    def test_index_and_search(self):
        vecs, frames = make_fake_embedding_output(self.root, "a", 10)
        res = self._indexer().index_video("a")
        self.assertEqual(res["num_indexed"], 10)
        self.assertEqual(res["collection_name"], self.col_a)
        hits = self._searcher().search(vecs[3], top_k=5)
        self.assertEqual(len(hits), 5)
        self.assertEqual(hits[0]["frame_filename"], frames[3]["frame_filename"])
        self.assertEqual(hits[0]["timestamp"], "00:00:03")
        self.assertEqual(hits[0]["video_name"], "a")
        self.assertGreater(hits[0]["score"], 0.99)

    def test_multiple_videos_and_filter(self):
        v1, _ = make_fake_embedding_output(self.root, "a", 5, seed=1)
        make_fake_embedding_output(self.root, "b", 7, seed=2)
        ix = self._indexer()
        ix.index_video("a")
        ix.index_video("b")
        c = self.col_a
        self.assertEqual((self.store.count(c), self.store.count(c, "a"), self.store.count(c, "b")), (12, 5, 7))
        hits = self._searcher().search(v1[0], top_k=10, video_name="a")
        self.assertTrue(hits and all(h["video_name"] == "a" for h in hits))

    def test_reindex_idempotent(self):
        make_fake_embedding_output(self.root, "a", 4, seed=3)
        ix = self._indexer()
        ix.index_video("a")
        ix.index_video("a")
        self.assertEqual(self.store.count(self.col_a, "a"), 4)

    # ---- per-model collections ----
    def test_models_get_separate_collections_even_with_same_dim(self):
        vA, _ = make_fake_embedding_output(self.root, "vid", 5, dim=16, seed=1, model_name=MODEL_A)
        ix = self._indexer()
        ix.index_video("vid")
        make_fake_embedding_output(self.root, "vid", 3, dim=16, seed=2, model_name=MODEL_B)
        ix.index_video("vid")
        self.assertEqual(self.store.count(self.cfg.collection_for(MODEL_A)), 5)
        self.assertEqual(self.store.count(self.cfg.collection_for(MODEL_B)), 3)

    def test_search_wrong_model_raises(self):
        vecs, _ = make_fake_embedding_output(self.root, "a", 3)
        self._indexer().index_video("a")
        with self.assertRaises(ValueError):
            self._searcher(MODEL_B).search(vecs[0])   # nothing indexed for model B

    # ---- stale-point handling ----
    def test_reindex_with_fewer_frames_removes_stale_points(self):
        make_fake_embedding_output(self.root, "a", 6, seed=4)
        ix = self._indexer()
        ix.index_video("a")
        self.assertEqual(self.store.count(self.col_a, "a"), 6)
        make_fake_embedding_output(self.root, "a", 4, seed=4)   # video re-processed: fewer frames
        res = ix.index_video("a")
        self.assertEqual(res["num_stale_removed"], 2)
        self.assertEqual(self.store.count(self.col_a, "a"), 4)

    def test_failed_upsert_keeps_old_data(self):
        make_fake_embedding_output(self.root, "a", 6, seed=5)
        ix = self._indexer()
        ix.index_video("a")
        make_fake_embedding_output(self.root, "a", 3, seed=5)
        with mock.patch.object(QdrantStore, "upsert", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                ix.index_video("a")
        self.assertEqual(self.store.count(self.col_a, "a"), 6)   # old points NOT deleted

    # ---- indexing validation ----
    def test_count_mismatch_raises(self):
        d = self.root / "bad" / "embeddings"
        d.mkdir(parents=True)
        np.save(d / "embeddings.npy", l2_normalize(np.ones((5, 16), dtype=np.float32)))
        (d / "embedding_metadata.json").write_text(json.dumps(
            {"model_name": MODEL_A, "frames": [{"frame_filename": "a.jpg"}]}))
        with self.assertRaises(IndexingValidationError):
            self._indexer().index_video("bad")

    def test_declared_dim_mismatch_raises(self):
        make_fake_embedding_output(self.root, "a", 3, dim=16)
        p = self.root / "a" / "embeddings" / "embedding_metadata.json"
        meta = json.loads(p.read_text())
        meta["embedding_dim"] = 512
        p.write_text(json.dumps(meta))
        with self.assertRaises(IndexingValidationError):
            self._indexer().index_video("a")

    def test_missing_model_name_raises(self):
        make_fake_embedding_output(self.root, "a", 3)
        p = self.root / "a" / "embeddings" / "embedding_metadata.json"
        meta = json.loads(p.read_text())
        del meta["model_name"]
        p.write_text(json.dumps(meta))
        with self.assertRaises(IndexingValidationError):
            self._indexer().index_video("a")

    def test_nan_vectors_raise(self):
        vecs, _ = make_fake_embedding_output(self.root, "nan", 3)
        vecs[1, 0] = np.nan
        np.save(self.root / "nan" / "embeddings" / "embeddings.npy", vecs)
        with self.assertRaises(IndexingValidationError):
            self._indexer().index_video("nan")

    def test_duplicate_frame_filenames_raise(self):
        vecs, frames = make_fake_embedding_output(self.root, "dup", 3)
        frames[2]["frame_filename"] = frames[0]["frame_filename"]
        (self.root / "dup" / "embeddings" / "embedding_metadata.json").write_text(
            json.dumps({"model_name": MODEL_A, "embedding_dim": 16, "frames": frames}))
        with self.assertRaises(IndexingValidationError):
            self._indexer().index_video("dup")

    def test_missing_files_raise(self):
        with self.assertRaises(FileNotFoundError):
            self._indexer().index_video("nope")

    def test_dimension_mismatch_in_same_collection_raises(self):
        make_fake_embedding_output(self.root, "a", 3, dim=16)
        ix = self._indexer()
        ix.index_video("a")
        make_fake_embedding_output(self.root, "c", 3, dim=32, seed=5)   # same model name, new dim
        with self.assertRaises(QdrantStoreError):
            ix.index_video("c")

    # ---- query validation ----
    def test_query_dimension_mismatch_raises(self):
        make_fake_embedding_output(self.root, "a", 3, dim=16)
        self._indexer().index_video("a")
        with self.assertRaises(ValueError):
            self._searcher().search(np.ones(32, dtype=np.float32))

    def test_nonfinite_query_raises(self):
        make_fake_embedding_output(self.root, "a", 3, dim=16)
        self._indexer().index_video("a")
        q = np.ones(16, dtype=np.float32)
        q[0] = np.nan
        with self.assertRaises(ValueError):
            self._searcher().search(q)

    def test_bad_top_k_raises(self):
        make_fake_embedding_output(self.root, "a", 3, dim=16)
        self._indexer().index_video("a")
        for bad in (0, -1, 2.5):
            with self.assertRaises(ValueError):
                self._searcher().search(np.ones(16, dtype=np.float32), top_k=bad)

    def test_search_before_any_index_raises(self):
        with self.assertRaises(ValueError):
            self._searcher().search(np.ones(16, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
