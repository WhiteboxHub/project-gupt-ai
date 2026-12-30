"""Application service shared by HTTP, WebSocket and platform adapters."""
import base64
from datetime import datetime, timezone
import os
from uuid import uuid4
from pydantic import ValidationError
from gupt_ai.agents.specialists import AnswerAgent, AnswerStyle, ConversationAgent
from gupt_ai.agents.summarizer import SummarizerAgent
from gupt_ai.graph.interview import build_interview_graph
from gupt_ai.intents.extractor import QuestionExtractor
from gupt_ai.llm.base import ModelNotConfigured, ModelProvider, ModelResponseError
from gupt_ai.llm.provider import provider_from_env
from gupt_ai.memory.context import ContextManager, ContextPolicy
from gupt_ai.memory.store import MemoryStore, SQLiteStore
from gupt_ai.models import (
    CodingContext, DispatchResult, InputEvent, ScreenshotAnalysis, SessionProfile,
    SessionState, Source, Turn,
)
from gupt_ai.prompts import load_prompt


class InterviewService:
    def __init__(self, model: ModelProvider, store: MemoryStore | None = None,
                 style: AnswerStyle = AnswerStyle(), policy: ContextPolicy = ContextPolicy()):
        self.model = model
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
                updated = output["session"]
                code_blocks = [block.content for block in result.blocks if block.kind == "code"]
                if updated.coding_context and code_blocks:
                    updated.coding_context.latest_code = code_blocks[-1]
                    updated.coding_context.last_updated = datetime.now(timezone.utc).isoformat()
                self.store.save(session_id, updated)
            return session_id, result

    def analyze_screenshot(self, image: bytes, media_type: str, question: str = "",
                           session_id: str | None = None) -> tuple[str, ScreenshotAnalysis, str]:
        """Analyze one image; persist extracted text/code only, never the image bytes."""
        if not hasattr(self.model, "analyze_image"):
            raise ModelNotConfigured("The configured model adapter does not support image input.")
        session_id = session_id or uuid4().hex
        data_url = f"data:{media_type};base64," + base64.b64encode(image).decode("ascii")
        user = (
            "Analyze this interview screenshot. The user's instruction/question is: "
            + (question.strip() or "Identify the coding problem and propose a complete solution if the screenshot asks for one.")
            + "\nReturn the structured analysis. If the image contains a problem statement asking for code, solve it."
        )
        raw = self.model.analyze_image(
            purpose="vision", system=load_prompt("screenshot"), user=user, image_data_url=data_url
        )
        if len(raw) > 100000:
            raise ModelResponseError("Vision model response is too large.")
        try:
            analysis = ScreenshotAnalysis.model_validate_json(raw)
        except ValidationError as exc:
            raise ModelResponseError("Vision model returned invalid screenshot analysis.") from exc

        problem = analysis.problem_statement or analysis.interviewer_question or question.strip()
        current_code = analysis.generated_code or analysis.visible_code
        coding_context = CodingContext(
            original_problem=problem,
            language=analysis.programming_language,
            original_code=analysis.visible_code,
            latest_code=current_code,
            constraints=analysis.constraints,
            proposed_approach=analysis.proposed_approach,
            last_updated=datetime.now(timezone.utc).isoformat(),
        )
        with self.store.session_lock(session_id):
            session = self.store.load(session_id)
            session.coding_context = coding_context
            answer_text = question.strip() or analysis.interviewer_question or problem or "Analyze the screenshot"
            response = self._screenshot_markdown(analysis)
            session.recent.append(Turn(
                source=Source.CHAT, text=answer_text,
                questions=[answer_text] if answer_text else [], answer=response,
            ))
            session.recent = session.recent[-12:]
            self.store.save(session_id, session)
        return session_id, analysis, response

    @staticmethod
    def _screenshot_markdown(analysis: ScreenshotAnalysis) -> str:
        parts = []
        fence = chr(96) * 3
        if analysis.problem_statement:
            parts.append("**Problem identified**\n" + analysis.problem_statement)
        if analysis.proposed_approach:
            parts.append("**Proposed approach**\n" + analysis.proposed_approach)
        code = analysis.generated_code
        if code:
            language = analysis.programming_language or ""
            parts.append(f"**Solution**\n{fence}{language}\n{code}\n{fence}")
        elif analysis.visible_code:
            language = analysis.programming_language or ""
            parts.append(f"**Code identified**\n{fence}{language}\n{analysis.visible_code}\n{fence}")
        if analysis.explanation:
            parts.append("**Explanation**\n" + analysis.explanation)
        if analysis.time_complexity:
            parts.append("**Time complexity:** " + analysis.time_complexity)
        if analysis.space_complexity:
            parts.append("**Space complexity:** " + analysis.space_complexity)
        if analysis.clarification_needed:
            parts.append("**Clarification needed**\n" + analysis.clarification_needed)
        return "\n\n".join(parts) or "I could not identify a clear coding problem in this screenshot. Please provide a clearer screenshot or repeat the question."

    def delete_session(self, session_id: str):
        with self.store.session_lock(session_id):
            self.store.delete(session_id)


def service_from_env(model: ModelProvider | None = None) -> InterviewService:
    sqlite_path = os.getenv("GUPT_SESSION_DB")
    store = SQLiteStore(sqlite_path) if sqlite_path else MemoryStore()
    style = AnswerStyle(max_bullets=int(os.getenv("GUPT_ANSWER_MAX_BULLETS", "5")),
                        max_chars_per_bullet=int(os.getenv("GUPT_ANSWER_MAX_BULLET_CHARS", "220")))
    return InterviewService(model if model is not None else provider_from_env(), store, style)
