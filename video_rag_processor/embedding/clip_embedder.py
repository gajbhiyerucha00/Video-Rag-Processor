"""CLIP embedder (Hugging Face Transformers)."""
from typing import List, Union

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .embedding_model import BaseEmbedder
from .utils import resolve_device, l2_normalize, setup_logger, extract_feature_tensor

logger = setup_logger(__name__)
DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"


class CLIPEmbedder(BaseEmbedder):
    model_type = "clip"

    def __init__(self, model_name: str = None, device: str = "auto"):
        self._model_name = model_name or DEFAULT_CLIP_MODEL
        self.device = resolve_device(device)
        logger.info("Loading CLIP model '%s' on %s ...", self._model_name, self.device)
        self.model = CLIPModel.from_pretrained(self._model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(self._model_name)
        self._dim = self.model.config.projection_dim

    @property
    def embedding_dim(self) -> int: return self._dim

    @property
    def model_name(self) -> str: return self._model_name

    @torch.inference_mode()
    def embed_images(self, images: List[Image.Image]) -> np.ndarray:
        if not images:
            return np.empty((0, self._dim), dtype=np.float32)
        inputs = {k: v.to(self.device) for k, v in self.processor(images=images, return_tensors="pt").items()}
        feats = extract_feature_tensor(self.model.get_image_features(**inputs))
        return l2_normalize(feats.detach().cpu().numpy())

    @torch.inference_mode()
    def embed_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        single = isinstance(texts, str)
        lst = [texts] if single else list(texts)
        inputs = self.processor(text=lst, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        feats = extract_feature_tensor(self.model.get_text_features(**inputs))
        out = l2_normalize(feats.detach().cpu().numpy())
        return out[0] if single else out
