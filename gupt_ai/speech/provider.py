"""Optional batch transcription adapter. Incremental STT is a separate protocol."""
import os
from urllib.parse import urlsplit

import httpx

from gupt_ai.speech.base import UnconfiguredSpeechToText


class BatchTranscriptionProvider:
    _types = {
        "audio/webm": "audio.webm",
        "audio/wav": "audio.wav",
        "audio/x-wav": "audio.wav",
        "audio/mpeg": "audio.mp3",
        "audio/mp4": "audio.m4a",
        "audio/ogg": "audio.ogg",
    }

    def __init__(self, base_url: str, model: str, key: str = ""):
        parsed = urlsplit(base_url)
        if parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
            raise ValueError("Invalid transcription base URL")
        if parsed.scheme != "https" and not (
            parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        ):
            raise ValueError("Transcription endpoint must use HTTPS or local loopback HTTP")
        self.url = base_url.rstrip("/") + "/audio/transcriptions"
        self.model = model
        self.key = key

    def transcribe(self, audio: bytes, content_type: str) -> str:
        media = content_type.split(";", 1)[0].strip().lower()
        if media not in self._types:
            raise ValueError("Unsupported audio content type")
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        with httpx.Client(timeout=45, follow_redirects=False) as client:
            response = client.post(
                self.url,
                headers=headers,
                data={"model": self.model},
                files={"file": (self._types[media], audio, media)},
            )
            response.raise_for_status()
            text = response.json()["text"]
            if not isinstance(text, str) or len(text) > 20000:
                raise ValueError("Invalid transcription result")
            return text


def speech_provider_from_config(api_key: str):
    if not api_key:
        return UnconfiguredSpeechToText()
    return BatchTranscriptionProvider(
        "https://api.openai.com/v1",
        os.getenv("GUPT_STT_MODEL", "whisper-1"),
        api_key,
    )


def speech_provider_from_env():
    url, model = os.getenv("GUPT_STT_BASE_URL"), os.getenv("GUPT_STT_MODEL")
    if not url or not model:
        return UnconfiguredSpeechToText()
    return BatchTranscriptionProvider(url, model, os.getenv("GUPT_STT_API_KEY", ""))
