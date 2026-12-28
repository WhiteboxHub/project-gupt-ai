"""Structured question extraction; deterministic fallback is deliberately limited."""
import re
from gupt_ai.llm.base import ModelNotConfigured, ModelProvider, structured
from gupt_ai.models import InputEvent, IntentDecision, IntentType, SessionState, Source
from gupt_ai.prompts import load_prompt


class QuestionExtractor:
    def __init__(self, model: ModelProvider):
        self.model = model

    def classify(self, event: InputEvent, session: SessionState) -> IntentDecision:
        if event.source == Source.MICROPHONE and not event.final:
            return IntentDecision(intent=IntentType.CONVERSATION, confidence=1, reason="Partial transcript")
        payload = {
            "source": event.source.value, "text": event.text, "summary": session.summary,
            "recent": [t.model_dump(mode="json") for t in session.recent[-3:]],
            "coding_context": session.coding_context.model_dump() if session.coding_context else None,
        }
        try:
            return structured(self.model, purpose="intent", system=load_prompt("intent"), payload=payload, schema=IntentDecision)
        except ModelNotConfigured:
            return self.baseline(event)

    @staticmethod
    def baseline(event: InputEvent) -> IntentDecision:
        text = event.text.strip()
        lower = text.lower()
        if not text:
            return IntentDecision(intent=IntentType.UNKNOWN, confidence=0, reason="Empty input")
        if re.fullmatch(r"(okay|ok|yes|no|thanks|thank you|hmm|right|hello|hi)[.! ]*", lower):
            return IntentDecision(intent=IntentType.CONVERSATION, confidence=.9, reason="Short conversational utterance")
        kind = IntentType.UNKNOWN
        if re.search(r"\b(system design|design a|design an|architect a)\b", lower):
            kind = IntentType.SYSTEM_DESIGN
        elif re.search(r"\b(write|implement|code|debug|fix|optimize|modify)\b.*\b(code|program|function|algorithm|python|java|javascript|linked list|solution)\b", lower):
            kind = IntentType.CODING
        elif re.search(r"\b(your resume|your experience|your previous project|tell me about yourself)\b", lower):
            kind = IntentType.RESUME
        elif re.match(r"^(and |also )?(what about|how about|why is that|can you elaborate|elaborate|explain more)", lower):
            kind = IntentType.FOLLOW_UP
        elif "?" in text or re.match(r"^(what|why|how|when|where|who|explain|describe|tell me|compare|can you|could you)\b", lower):
            kind = IntentType.QUESTION
        elif event.source == Source.CHAT:
            kind = IntentType.INSTRUCTION
        else:
            kind = IntentType.CONVERSATION
        questions = [text] if kind not in (IntentType.CONVERSATION, IntentType.UNKNOWN) else []
        return IntentDecision(intent=kind, questions=questions, confidence=.65, reason="Rule-based fallback (no model configured)")
