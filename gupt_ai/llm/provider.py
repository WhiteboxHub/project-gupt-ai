"""Configurable OpenAI-compatible text and vision providers.

The native desktop can update the selected provider at runtime through the
local authenticated API. Provider credentials are never returned by this module.
"""
import os
import re
import threading
from urllib.parse import urlsplit

import httpx

from gupt_ai.llm.base import ModelResponseError, UnconfiguredModel


class OpenAICompatibleProvider:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 30, client=None):
        parsed = urlsplit(base_url)
        if parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
            raise ValueError("Invalid model base URL")
        if parsed.scheme != "https" and not (
            parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        ):
            raise ValueError("Model endpoint must use HTTPS or local loopback HTTP")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.client = client

    def _post(self, request: dict, purpose: str) -> str:
        model = os.getenv("GUPT_LLM_MODEL_" + purpose.upper(), self.model)
        request["model"] = model
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            if self.client is not None:
                response = self.client.post(self.url, json=request, headers=headers, timeout=self.timeout)
            else:
                with httpx.Client(follow_redirects=False, timeout=self.timeout) as client:
                    response = client.post(self.url, json=request, headers=headers)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty response")
            return content
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise ModelResponseError("Model provider request failed.") from exc

    def complete(self, *, purpose: str, system: str, user: str) -> str:
        return self._post({
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        }, purpose)

    def analyze_image(self, *, purpose: str, system: str, user: str, image_data_url: str) -> str:
        if not image_data_url.startswith((
            "data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,"
        )):
            raise ValueError("Unsupported image data URL")
        request = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "text", "text": user},
                    {"type": "image_url", "image_url": {"url": image_data_url, "detail": "high"}},
                ]},
            ]
        }
        return self._post(request, purpose)


class DynamicModelProvider:
    """Thread-safe provider holder shared by every LangGraph agent."""

    def __init__(self, provider=None):
        self._lock = threading.RLock()
        self._provider = provider or UnconfiguredModel()

    def configure(self, provider) -> None:
        with self._lock:
            self._provider = provider

    def complete(self, *, purpose: str, system: str, user: str) -> str:
        with self._lock:
            provider = self._provider
        return provider.complete(purpose=purpose, system=system, user=user)

    def analyze_image(self, *, purpose: str, system: str, user: str, image_data_url: str) -> str:
        with self._lock:
            provider = self._provider
        return provider.analyze_image(
            purpose=purpose, system=system, user=user, image_data_url=image_data_url
        )


def provider_from_config(provider: str, model: str, api_key: str):
    """Build a provider using an allow-listed HTTPS endpoint.

    Gemini uses Google's OpenAI-compatible endpoint, so the Windows UI can keep
    its existing OpenAI/Gemini provider selector while LangGraph stays vendor-neutral.
    """
    provider_name = provider.strip().lower()
    model_name = model.strip()
    if provider_name not in {"openai", "gemini"}:
        raise ValueError("Unsupported LLM provider")
    if not model_name or len(model_name) > 120 or not re.fullmatch(r"[A-Za-z0-9._:/-]+", model_name):
        raise ValueError("Invalid model name")
    if not api_key or len(api_key) > 4096 or any(ord(ch) < 32 for ch in api_key):
        raise ValueError("A valid provider API key is required")

    base_url = (
        "https://api.openai.com/v1"
        if provider_name == "openai"
        else "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    return OpenAICompatibleProvider(
        base_url=base_url,
        model=model_name,
        api_key=api_key,
        timeout=float(os.getenv("GUPT_LLM_TIMEOUT_SECONDS", "45")),
    )


def provider_from_env():
    url, model = os.getenv("GUPT_LLM_BASE_URL"), os.getenv("GUPT_LLM_MODEL")
    if not url or not model:
        return UnconfiguredModel()
    return OpenAICompatibleProvider(
        url, model, os.getenv("GUPT_LLM_API_KEY", ""),
        timeout=float(os.getenv("GUPT_LLM_TIMEOUT_SECONDS", "45")),
    )
