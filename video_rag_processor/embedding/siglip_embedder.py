"""SigLIP embedder (Hugging Face Transformers)."""
from typing import List, Union

import numpy as np
import torch
from PIL import Image
from transformers import SiglipModel, SiglipProcessor

from .embedding_model import BaseEmbedder
from .utils import resolve_device, l2_normalize, setup_logger, extract_feature_tensor

logger = setup_logger(__name__)
DEFAULT_SIGLIP_MODEL = "google/siglip-base-patch16-224"


class SiglipEmbedder(BaseEmbedder):
    model_type = "siglip"

    def __init__(self, model_name: str = None, device: str = "auto"):
        self._model_name = model_name or DEFAULT_SIGLIP_MODEL
        self.device = resolve_device(device)
        logger.info("Loading SigLIP model '%s' on %s ...", self._model_name, self.device)
        self.model = SiglipModel.from_pretrained(self._model_name).to(self.device).eval()
        self.processor = SiglipProcessor.from_pretrained(self._model_name)
        # Don't rely on a projection_dim attribute: probe the real output size.
        self._dim = self._probe_dim()

    def _probe_dim(self) -> int:
        with torch.inference_mode():
            inputs = self.processor(text=["probe"], return_tensors="pt", padding="max_length", truncation=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            return int(extract_feature_tensor(self.model.get_text_features(**inputs)).shape[-1])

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
        # SigLIP was trained with fixed-length padding.
        inputs = self.processor(text=lst, return_tensors="pt", padding="max_length", truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        feats = extract_feature_tensor(self.model.get_text_features(**inputs))
        out = l2_normalize(feats.detach().cpu().numpy())
        return out[0] if single else out
