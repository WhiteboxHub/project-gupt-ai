"""Application service shared by HTTP, WebSocket and platform adapters."""
import os
from uuid import uuid4
from gupt_ai.agents.specialists import AnswerAgent, AnswerStyle, ConversationAgent
from gupt_ai.agents.summarizer import SummarizerAgent
from gupt_ai.graph.interview import build_interview_graph
from gupt_ai.intents.extractor import QuestionExtractor
from gupt_ai.llm.base import ModelProvider
from gupt_ai.llm.provider import provider_from_env
from gupt_ai.memory.context import ContextManager, ContextPolicy
from gupt_ai.memory.store import MemoryStore, SQLiteStore
from gupt_ai.models import DispatchResult, InputEvent, SessionProfile, SessionState


class InterviewService:
    def __init__(self, model: ModelProvider, store: MemoryStore | None = None,
                 style: AnswerStyle = AnswerStyle(), policy: ContextPolicy = ContextPolicy()):
        self.store = store if store is not None else MemoryStore()
        self.graph = build_interview_graph(
            QuestionExtractor(model), AnswerAgent(model, style), ConversationAgent(model),
            ContextManager(SummarizerAgent(model), policy))

    def create_session(self, profile: SessionProfile) -> str:
        session_id = uuid4().hex
        with self.store.session_lock(session_id):
            self.store.save(session_id, SessionState(profile=profile))
        return session_id

    def dispatch(self, event: InputEvent, session_id: str | None = None) -> tuple[str, DispatchResult]:
        session_id = session_id or uuid4().hex
        with self.store.session_lock(session_id):
            session = self.store.load(session_id)
            output = self.graph.invoke({"event": event, "session": session})
            result = output["result"]
            if result.status == "completed":
                self.store.save(session_id, output["session"])
            return session_id, result

    def delete_session(self, session_id: str):
        with self.store.session_lock(session_id):
            self.store.delete(session_id)


def service_from_env() -> InterviewService:
    sqlite_path = os.getenv("GUPT_SESSION_DB")
    store = SQLiteStore(sqlite_path) if sqlite_path else MemoryStore()
    style = AnswerStyle(max_bullets=int(os.getenv("GUPT_ANSWER_MAX_BULLETS", "5")),
                        max_chars_per_bullet=int(os.getenv("GUPT_ANSWER_MAX_BULLET_CHARS", "220")))
    return InterviewService(provider_from_env(), store, style)
