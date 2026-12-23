"""Independent summary agent. Never answers the user."""
from pydantic import BaseModel, Field
from gupt_ai.llm.base import ModelProvider, structured
from gupt_ai.models import Turn
from gupt_ai.prompts import load_prompt


class Summary(BaseModel):
    summary: str = Field(max_length=16000)


class SummarizerAgent:
    def __init__(self, model: ModelProvider):
        self.model = model

    def run(self, previous: str, turns: list[Turn], limit: int) -> str:
        result = structured(self.model, purpose="summary", system=load_prompt("summarizer"),
                            payload={"previous_summary": previous, "old_turns": [t.model_dump(mode="json") for t in turns],
                                     "character_budget": limit}, schema=Summary)
        return result.summary[:limit]
