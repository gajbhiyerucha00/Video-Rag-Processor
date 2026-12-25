"""
Generative-model clients behind one small interface. Plain HTTPS via the standard library: no SDK
dependency, and anything speaking the OpenAI chat format (local servers such as Ollama / LM Studio / vLLM)
works through `OpenAICompatibleClient` with a different `base_url`.
"""
import json
import logging
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .config import LLMConfig
from .exceptions import ConfigurationError, LLMError

logger = logging.getLogger("video_rag.llm")


@dataclass
class ImagePart:
    data_b64: str
    media_type: str = "image/jpeg"
    label: str = ""                  # text shown to the model just before the image


@dataclass
class LLMRequest:
    system: str
    user_text: str
    images: List[ImagePart] = field(default_factory=list)
    max_tokens: int = 800
    temperature: Optional[float] = None


@dataclass
class LLMResponse:
    text: str
    model: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)


class LLMClient(ABC):
    provider = "base"
    model = ""

    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResponse:
        ...


def _post_json(url: str, headers: Dict[str, str], payload: dict, timeout: float,
               max_retries: int, backoff_sec: float) -> dict:
    """POST JSON; retry timeouts, connection errors, 408/429 and 5xx with exponential backoff."""
    body = json.dumps(payload).encode("utf-8")
    last = "unknown error"
    for attempt in range(max_retries + 1):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
            try:
                return json.loads(raw)
            except ValueError as exc:
                raise LLMError(f"The model server returned invalid JSON: {raw[:200]!r}") from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            if exc.code in (408, 429) or exc.code >= 500:
                last = f"HTTP {exc.code}: {detail}"
            else:
                raise LLMError(f"HTTP {exc.code}: {detail}") from exc   # auth / bad request: do not retry
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = f"connection problem: {getattr(exc, 'reason', exc)}"
        if attempt < max_retries:
            logger.warning("Model request failed (%s); retrying (%d/%d)", last, attempt + 1, max_retries)
            time.sleep(backoff_sec * (2 ** attempt))
    raise LLMError(f"Model request failed after {max_retries + 1} attempt(s): {last}")


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(self, model: str, api_key: str, base_url: str = "https://api.anthropic.com",
                 timeout_sec: float = 60.0, max_retries: int = 3, backoff_sec: float = 1.0,
                 anthropic_version: str = "2023-06-01"):
        self.model, self.api_key, self.base_url = model, api_key, base_url.rstrip("/")
        self.timeout_sec, self.max_retries, self.backoff_sec = timeout_sec, max_retries, backoff_sec
        self.anthropic_version = anthropic_version

    def generate(self, request: LLMRequest) -> LLMResponse:
        content: List[dict] = []
        for image in request.images:                      # images first, each preceded by its label
            if image.label:
                content.append({"type": "text", "text": image.label})
            content.append({"type": "image", "source": {"type": "base64", "media_type": image.media_type,
                                                        "data": image.data_b64}})
        content.append({"type": "text", "text": request.user_text})
        payload: Dict[str, Any] = {"model": self.model, "max_tokens": request.max_tokens,
                                   "system": request.system, "messages": [{"role": "user", "content": content}]}
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        headers = {"content-type": "application/json", "x-api-key": self.api_key,
                   "anthropic-version": self.anthropic_version}
        data = _post_json(f"{self.base_url}/v1/messages", headers, payload,
                          self.timeout_sec, self.max_retries, self.backoff_sec)
        text = "".join(b.get("text", "") for b in data.get("content", []) if isinstance(b, dict) and b.get("type") == "text")
        if not text.strip():
            raise LLMError("The model returned no text.")
        return LLMResponse(text=text, model=data.get("model", self.model), usage=data.get("usage", {}))


class OpenAICompatibleClient(LLMClient):
    provider = "openai"

    def __init__(self, model: str, api_key: Optional[str] = None, base_url: str = "https://api.openai.com/v1",
                 timeout_sec: float = 60.0, max_retries: int = 3, backoff_sec: float = 1.0):
        self.model, self.api_key, self.base_url = model, api_key, base_url.rstrip("/")
        self.timeout_sec, self.max_retries, self.backoff_sec = timeout_sec, max_retries, backoff_sec

    def generate(self, request: LLMRequest) -> LLMResponse:
        content: List[dict] = []
        for image in request.images:
            if image.label:
                content.append({"type": "text", "text": image.label})
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:{image.media_type};base64,{image.data_b64}"}})
        content.append({"type": "text", "text": request.user_text})
        payload: Dict[str, Any] = {"model": self.model, "max_tokens": request.max_tokens,
                                   "messages": [{"role": "system", "content": request.system},
                                                {"role": "user", "content": content}]}
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        data = _post_json(f"{self.base_url}/chat/completions", headers, payload,
                          self.timeout_sec, self.max_retries, self.backoff_sec)
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected response format from the model server: {str(data)[:200]}") from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMError("The model returned no text.")
        return LLMResponse(text=text, model=data.get("model", self.model), usage=data.get("usage", {}))


def build_llm_client(cfg: LLMConfig) -> Optional[LLMClient]:
    """The configured client, or None for provider 'none' (extractive answers without any model)."""
    if cfg.provider == "none":
        return None
    if not cfg.model:
        raise ConfigurationError(f"llm.model is required for provider '{cfg.provider}'")
    default_env = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}[cfg.provider]
    key = cfg.api_key or os.environ.get(cfg.api_key_env or default_env)
    common = dict(timeout_sec=cfg.timeout_sec, max_retries=cfg.max_retries)
    if cfg.provider == "anthropic":
        if not key:
            raise ConfigurationError(f"No API key: set the {cfg.api_key_env or default_env} environment variable "
                                     f"(or llm.api_key).")
        return AnthropicClient(cfg.model, key, **({"base_url": cfg.base_url} if cfg.base_url else {}), **common)
    if not key and not cfg.base_url:                       # the hosted OpenAI API needs a key; local servers often don't
        raise ConfigurationError(f"No API key: set the {cfg.api_key_env or default_env} environment variable "
                                 f"(or llm.api_key), or set llm.base_url for a local server.")
    return OpenAICompatibleClient(cfg.model, key, **({"base_url": cfg.base_url} if cfg.base_url else {}), **common)