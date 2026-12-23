"""Speech-to-text provider boundary; provider choice is intentionally deferred."""

from typing import Protocol


class SpeechToTextProvider(Protocol):
    def transcribe(self, audio: bytes, content_type: str) -> str:
        """Transcribe one complete audio payload into text."""


class SpeechToTextNotConfigured(RuntimeError):
    pass


class UnconfiguredSpeechToText:
    def transcribe(self, audio: bytes, content_type: str) -> str:
        raise SpeechToTextNotConfigured(
            "No speech-to-text provider is configured. Select a provider and implement SpeechToTextProvider."
        )
