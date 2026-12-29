"""Platform-independent input, output and session contracts."""
from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class Source(str, Enum):
    MICROPHONE = "microphone"
    CHAT = "chat"


class IntentType(str, Enum):
    CONVERSATION = "conversation"
    QUESTION = "question"
    FOLLOW_UP = "follow_up"
    CODING = "coding"
    SYSTEM_DESIGN = "system_design"
    RESUME = "resume_question"
    INSTRUCTION = "instruction"
    UNKNOWN = "unknown"


class InputEvent(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    source: Source = Source.CHAT
    final: bool = True


class IntentDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: IntentType
    questions: list[str] = Field(default_factory=list, max_length=6)
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(default="", max_length=500)


class ResponseBlock(BaseModel):
    kind: Literal["text", "bullets", "code", "diagram", "table"]
    content: str = Field(default="", max_length=20000)
    items: list[str] = Field(default_factory=list, max_length=20)
    language: str | None = Field(default=None, max_length=40)


class AgentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    blocks: list[ResponseBlock] = Field(min_length=1, max_length=12)

    def markdown(self) -> str:
        parts = []
        fence = chr(96) * 3
        for block in self.blocks:
            if block.kind == "bullets":
                parts.append("\n".join("- " + item for item in block.items))
            elif block.kind in ("code", "diagram"):
                language = "mermaid" if block.kind == "diagram" else (block.language or "")
                parts.append(f"{fence}{language}\n{block.content}\n{fence}")
            else:
                parts.append(block.content)
        return "\n\n".join(parts)


class CodingContext(BaseModel):
    """Text-only coding context; raw screenshots are never persisted."""
    original_problem: str = Field(default="", max_length=12000)
    language: str = Field(default="", max_length=40)
    original_code: str = Field(default="", max_length=30000)
    latest_code: str = Field(default="", max_length=30000)
    constraints: list[str] = Field(default_factory=list, max_length=30)
    proposed_approach: str = Field(default="", max_length=8000)
    last_updated: str = Field(default="", max_length=100)


class ScreenshotAnalysis(BaseModel):
    """Structured vision output for a single screenshot."""
    problem_statement: str = Field(default="", max_length=12000)
    programming_language: str = Field(default="", max_length=40)
    visible_code: str = Field(default="", max_length=30000)
    constraints: list[str] = Field(default_factory=list, max_length=30)
    interviewer_question: str = Field(default="", max_length=4000)
    proposed_approach: str = Field(default="", max_length=8000)
    generated_code: str = Field(default="", max_length=30000)
    explanation: str = Field(default="", max_length=8000)
    time_complexity: str = Field(default="", max_length=200)
    space_complexity: str = Field(default="", max_length=200)
    clarification_needed: str = Field(default="", max_length=2000)


class SessionProfile(BaseModel):
    resume: str = Field(default="", max_length=24000)
    job_description: str = Field(default="", max_length=12000)
    instructions: str = Field(default="", max_length=4000)


class Turn(BaseModel):
    source: Source
    text: str
    questions: list[str] = Field(default_factory=list)
    answer: str = ""


class SessionState(BaseModel):
    profile: SessionProfile = Field(default_factory=SessionProfile)
    summary: str = ""
    recent: list[Turn] = Field(default_factory=list)
    coding_context: CodingContext | None = None


class DispatchResult(BaseModel):
    intent: IntentType = IntentType.UNKNOWN
    confidence: float = 0
    classification_reason: str = ""
    questions: list[str] = Field(default_factory=list)
    route: str = "fallback"
    status: str
    response: str = ""
    blocks: list[ResponseBlock] = Field(default_factory=list)
