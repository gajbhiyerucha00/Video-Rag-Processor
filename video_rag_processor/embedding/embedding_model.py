"""Common interface for all embedders + factory."""
from abc import ABC, abstractmethod
from typing import List, Union

import numpy as np
from PIL import Image


class EmbeddingModelError(Exception):
    pass


class BaseEmbedder(ABC):
    model_type: str = "base"

    @property
    @abstractmethod
    def embedding_dim(self) -> int: ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    def embed_images(self, images: List[Image.Image]) -> np.ndarray:
        """Batch of PIL images -> (N, D) L2-normalized float32."""

    def embed_image(self, image: Image.Image) -> np.ndarray:
        return self.embed_images([image])[0]

    @abstractmethod
    def embed_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        """str -> (D,), list[str] -> (N, D); same space as embed_images."""


def get_embedder(model_type: str, model_name: str = None, device: str = "auto") -> BaseEmbedder:
    mt = (model_type or "").lower()
    if mt == "clip":
        from .clip_embedder import CLIPEmbedder
        return CLIPEmbedder(model_name=model_name, device=device)
    if mt == "siglip":
        from .siglip_embedder import SiglipEmbedder
        return SiglipEmbedder(model_name=model_name, device=device)
    raise EmbeddingModelError(f"Unsupported model_type: {model_type!r} (expected 'clip' or 'siglip')")
