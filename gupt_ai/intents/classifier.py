"""Intent classification abstractions and a deterministic starter classifier."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Intent:
    name: str
    confidence: float
    reason: str


class IntentClassifier(Protocol):
    def classify(self, text: str) -> Intent:
        """Return the best intent for a transcript."""


class KeywordIntentClassifier:
    """Small baseline classifier used until the production model is selected."""

    _rules: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("greeting", ("hello", "hi", "hey", "good morning", "good evening")),
        ("question", ("what", "why", "how", "when", "where", "who", "explain")),
        ("help_request", ("help me", "can you", "please", "i need")),
    )

    def classify(self, text: str) -> Intent:
        normalized = " ".join(text.lower().strip().split())
        if not normalized:
            return Intent("unknown", 0.0, "Empty transcript")
        for intent_name, phrases in self._rules:
            if any(phrase in normalized for phrase in phrases):
                return Intent(intent_name, 0.65, f"Matched baseline phrase for {intent_name}")
        return Intent("unknown", 0.0, "No baseline rule matched")
