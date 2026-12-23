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
        for block in self.blocks:
            if block.kind == "bullets":
                parts.append("\n".join("- " + item for item in block.items))
            elif block.kind in ("code", "diagram"):
                language = "mermaid" if block.kind == "diagram" else (block.language or "")
                parts.append(f"```{language}\n{block.content}\n```")
            else:
                parts.append(block.content)
        return "\n\n".join(parts)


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


class DispatchResult(BaseModel):
    intent: IntentType = IntentType.UNKNOWN
    confidence: float = 0
    classification_reason: str = ""
    questions: list[str] = Field(default_factory=list)
    route: str = "fallback"
    status: str
    response: str = ""
    blocks: list[ResponseBlock] = Field(default_factory=list)
