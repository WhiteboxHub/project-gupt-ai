"""Hybrid context: profile + bounded summary + recent turns."""
from dataclasses import dataclass
from gupt_ai.agents.summarizer import SummarizerAgent
from gupt_ai.llm.base import ModelNotConfigured, ModelResponseError
from gupt_ai.models import SessionState, Turn


@dataclass(frozen=True)
class ContextPolicy:
    recent_turns: int = 6
    recent_chars: int = 14000
    summary_chars: int = 4000

    def __post_init__(self):
        if min(self.recent_turns, self.recent_chars, self.summary_chars) < 1:
            raise ValueError("Context budgets must be positive")


class ContextManager:
    def __init__(self, summarizer: SummarizerAgent, policy: ContextPolicy = ContextPolicy()):
        self.summarizer, self.policy = summarizer, policy

    @staticmethod
    def size(turn: Turn) -> int:
        return len(turn.text) + len(turn.answer) + sum(map(len, turn.questions))

    def compact(self, session: SessionState) -> SessionState:
        state = session.model_copy(deep=True)
        removed = []
        total = sum(self.size(t) for t in state.recent)
        while state.recent and (len(state.recent) > self.policy.recent_turns or total > self.policy.recent_chars):
            old = state.recent.pop(0)
            total -= self.size(old)
            removed.append(old)
        if removed:
            try:
                state.summary = self.summarizer.run(state.summary, removed, self.policy.summary_chars)
            except (ModelNotConfigured, ModelResponseError):
                # Preserve bounded factual excerpts if the model is unavailable.
                chunks = [state.summary] + ["Question: " + " / ".join(t.questions or [t.text]) + "\nAnswer: " + t.answer for t in removed]
                state.summary = "\n".join(chunks)[-self.policy.summary_chars:]
        state.summary = state.summary[:self.policy.summary_chars]
        return state
