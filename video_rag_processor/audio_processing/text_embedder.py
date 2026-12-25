"""Sentence-Transformers text embedder for transcript segments and text queries.

This is the ONLY embedder used for transcripts. CLIP/SigLIP (visual space) are deliberately not
used here; the same model/prefix settings must be used for indexing and for queries.
"""
from typing import Any, List, Optional, Sequence, Union

import numpy as np

from .config import AudioProcessingConfig
from .exceptions import EmbeddingError
from .utils import l2_normalize, resolve_device, setup_logger


class TranscriptTextEmbedder:
    model_type = "sentence-transformers"

    def __init__(self, config: Optional[AudioProcessingConfig] = None, model: Any = None):
        """`model` may be injected (tests). It needs `.encode(list, batch_size=..., ...)` and
        `.get_sentence_embedding_dimension()`. Otherwise it is loaded lazily once and reused."""
        self.config = config or AudioProcessingConfig()
        self.logger = setup_logger("TranscriptTextEmbedder", self.config.log_level)
        self._model = model
        self.device = resolve_device(self.config.device)
        self._dim: Optional[int] = None

    # ---------------------------------------------------------------- properties
    @property
    def model_name(self) -> str:
        return self.config.text_embedding_model

    @property
    def normalize(self) -> bool:
        return self.config.normalize_embeddings

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingError("sentence-transformers is not installed. Run: pip install sentence-transformers") from exc
            self.logger.info("Loading text embedding model '%s' on %s ...", self.model_name, self.device)
            try:
                self._model = SentenceTransformer(self.model_name, device=self.device)
            except Exception as exc:
                raise EmbeddingError(f"Failed to load text embedding model '{self.model_name}': {exc}") from exc
        return self._model

    @property
    def embedding_dim(self) -> int:
        if self._dim is None:
            # sentence-transformers >= 5 renamed this method; support both names.
            getter = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
            dim = getter()
            if not dim:
                dim = int(self._encode(["dimension probe"]).shape[1])
            self._dim = int(dim)
        return self._dim

    # ---------------------------------------------------------------- embedding API
    def embed_text(self, text: str) -> np.ndarray:
        """One document/segment text -> (D,) float32."""
        self._check_text(text)
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: Sequence[str], prefix: Optional[str] = None) -> np.ndarray:
        """Batch of document texts -> (N, D) float32, row order == input order."""
        texts = list(texts)
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        for i, t in enumerate(texts):
            self._check_text(t, f"texts[{i}]")
        pre = self.config.document_prefix if prefix is None else prefix
        return self._encode([pre + t.strip() for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        """Search query -> (D,) float32, in the same space as the indexed segments."""
        self._check_text(text, "query")
        return self._encode([self.config.query_prefix + text.strip()])[0]

    # ---------------------------------------------------------------- internals
    @staticmethod
    def _check_text(text: Any, name: str = "text") -> None:
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{name} must be a non-empty string.")

    def _encode(self, texts: List[str]) -> np.ndarray:
        try:
            out = self.model.encode(texts, batch_size=self.config.text_embedding_batch_size,
                                    convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=False)
        except Exception as exc:
            raise EmbeddingError(f"Text embedding failed: {exc}") from exc
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            raise EmbeddingError(f"Model returned shape {arr.shape} for {len(texts)} texts.")
        if self._dim is not None and arr.shape[1] != self._dim:
            raise EmbeddingError(f"Model returned dim {arr.shape[1]}, expected {self._dim}.")
        if not np.isfinite(arr).all():
            raise EmbeddingError("Embeddings contain NaN/Inf.")
        return l2_normalize(arr) if self.normalize else arr