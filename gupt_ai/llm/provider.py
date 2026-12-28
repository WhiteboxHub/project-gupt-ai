"""Configurable OpenAI-compatible text and vision chat-completions adapter."""
import os
from urllib.parse import urlsplit
import httpx
from gupt_ai.llm.base import ModelResponseError, UnconfiguredModel


class OpenAICompatibleProvider:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 30, client=None):
        parsed = urlsplit(base_url)
        if parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
            raise ValueError("Invalid model base URL")
        if parsed.scheme != "https" and not (parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}):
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
        return self._post({"messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]}, purpose)

    def analyze_image(self, *, purpose: str, system: str, user: str, image_data_url: str) -> str:
        if not image_data_url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")):
            raise ValueError("Unsupported image data URL")
        request = {"messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "text", "text": user},
                {"type": "image_url", "image_url": {"url": image_data_url, "detail": "high"}},
            ]},
        ]}
        return self._post(request, purpose)


def provider_from_env():
    url, model = os.getenv("GUPT_LLM_BASE_URL"), os.getenv("GUPT_LLM_MODEL")
    if not url or not model:
        return UnconfiguredModel()
    return OpenAICompatibleProvider(url, model, os.getenv("GUPT_LLM_API_KEY", ""),
                                    timeout=float(os.getenv("GUPT_LLM_TIMEOUT_SECONDS", "45")))
