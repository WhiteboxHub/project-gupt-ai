"""Independent answer and conversation agents with structured output."""
from dataclasses import dataclass
from gupt_ai.llm.base import ModelProvider, ModelResponseError, structured
from gupt_ai.models import AgentResponse, InputEvent, IntentDecision, SessionState, ResponseBlock
from gupt_ai.prompts import load_prompt


@dataclass(frozen=True)
class AnswerStyle:
    max_bullets: int = 5
    max_chars_per_bullet: int = 220

    def __post_init__(self):
        if not 1 <= self.max_bullets <= 12 or not 40 <= self.max_chars_per_bullet <= 1000:
            raise ValueError("Invalid answer style")


def context(event: InputEvent, intent: IntentDecision, session: SessionState) -> dict:
    return {
        "text": event.text, "questions": intent.questions, "intent": intent.intent.value,
        "profile": session.profile.model_dump(), "summary": session.summary,
        "recent": [turn.model_dump(mode="json") for turn in session.recent],
        "coding_context": session.coding_context.model_dump() if session.coding_context else None,
    }


class AnswerAgent:
    def __init__(self, model: ModelProvider, style: AnswerStyle = AnswerStyle()):
        self.model, self.style = model, style

    def run(self, event: InputEvent, intent: IntentDecision, session: SessionState) -> AgentResponse:
        payload = context(event, intent, session)
        payload["style"] = {"max_bullets": self.style.max_bullets, "max_chars_per_bullet": self.style.max_chars_per_bullet}
        response = structured(self.model, purpose="answer", system=load_prompt("answer"), payload=payload, schema=AgentResponse)

        bullets = []
        structured_blocks = []
        for block in response.blocks:
            if block.kind == "bullets":
                bullets.extend(block.items)
            elif block.kind == "text":
                bullets.extend(line.strip(" -•") for line in block.content.splitlines() if line.strip())
            else:
                structured_blocks.append(block)

        bullets = [item.strip() for item in bullets if item.strip()]
        shortened = [
            item if len(item) <= self.style.max_chars_per_bullet
            else item[:self.style.max_chars_per_bullet - 1].rstrip() + "…"
            for item in bullets[:self.style.max_bullets]
        ]
        blocks = ([ResponseBlock(kind="bullets", items=shortened)] if shortened else []) + structured_blocks
        if not blocks:
            raise ModelResponseError("Answer agent returned no usable answer content")
        return AgentResponse(blocks=blocks[:12])


class ConversationAgent:
    def __init__(self, model: ModelProvider):
        self.model = model

    def run(self, event: InputEvent, intent: IntentDecision, session: SessionState) -> AgentResponse:
        response = structured(self.model, purpose="conversation", system=load_prompt("conversation"),
                              payload=context(event, intent, session), schema=AgentResponse)
        if not response.markdown().strip():
            raise ModelResponseError("Conversation agent returned an empty response")
        return response
