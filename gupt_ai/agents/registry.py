"""Agent registration contract. Specialist agents will be added later."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class AgentResult:
    status: str
    message: str
    data: dict | None = None


AgentHandler = Callable[[str], AgentResult]


class AgentRegistry:
    def __init__(self) -> None:
        self._handlers: dict[str, AgentHandler] = {}

    def register(self, intent_name: str, handler: AgentHandler) -> None:
        if not intent_name.strip():
            raise ValueError("intent_name cannot be empty")
        self._handlers[intent_name] = handler

    def get(self, intent_name: str) -> AgentHandler | None:
        return self._handlers.get(intent_name)

    def available_intents(self) -> list[str]:
        return sorted(self._handlers)
