"""Optional LLM providers, used ONLY to refine query classification (Phase 7 generates the answers).

Configurable and secret-safe: the key is read from the environment variable named in the config, at call time,
and is never logged or returned by the API. Uses the standard library only (no extra dependency).
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Optional

from .config import LLMConfig
from .exceptions import ConfigurationError, LLMProviderError


class LLMProvider:
    name = "none"

    def complete(self, system: str, user: str) -> str:
        raise LLMProviderError("No LLM provider configured")

    @property
    def configured(self) -> bool:
        return False


class NullProvider(LLMProvider):
    pass


class _HTTPProvider(LLMProvider):
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    @property
    def configured(self) -> bool:
        return bool(self.cfg.model) and (not self.cfg.api_key_env or bool(os.environ.get(self.cfg.api_key_env)))

    def _key(self) -> Optional[str]:
        return os.environ.get(self.cfg.api_key_env) if self.cfg.api_key_env else None

    def _post(self, url: str, headers: dict, body: dict) -> dict:
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise LLMProviderError(f"{self.name} returned HTTP {exc.code}") from None     # never echo headers / keys
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            raise LLMProviderError(f"{self.name} request failed: {type(exc).__name__}") from None


class AnthropicProvider(_HTTPProvider):
    name = "anthropic"

    def complete(self, system: str, user: str) -> str:
        key = self._key()
        if not key:
            raise LLMProviderError(f"environment variable {self.cfg.api_key_env!r} is not set")
        data = self._post(self.cfg.base_url or "https://api.anthropic.com/v1/messages",
                          {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                          {"model": self.cfg.model, "max_tokens": self.cfg.max_tokens, "system": system,
                           "messages": [{"role": "user", "content": user}]})
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


class OpenAICompatibleProvider(_HTTPProvider):
    """OpenAI, Azure-style gateways, Ollama, LM Studio, vLLM ... anything exposing /chat/completions."""
    name = "openai_compatible"

    def complete(self, system: str, user: str) -> str:
        headers = {"content-type": "application/json"}
        if self._key():
            headers["authorization"] = f"Bearer {self._key()}"
        data = self._post(self.cfg.base_url.rstrip("/") + "/chat/completions", headers,
                          {"model": self.cfg.model, "max_tokens": self.cfg.max_tokens, "temperature": 0,
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise LLMProviderError("unexpected response format from provider") from None


def create_provider(cfg: LLMConfig) -> LLMProvider:
    if cfg.provider == "none":
        return NullProvider()
    if cfg.provider == "anthropic":
        return AnthropicProvider(cfg)
    if cfg.provider == "openai_compatible":
        return OpenAICompatibleProvider(cfg)
    raise ConfigurationError(f"unknown llm provider {cfg.provider!r}")