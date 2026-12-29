"""Stateful interview workflow, with intent-aware routing and bounded context."""
from typing import TypedDict

from langgraph.graph import START, END, StateGraph

from gupt_ai.agents.specialists import AnswerAgent, ConversationAgent
from gupt_ai.intents.extractor import QuestionExtractor
from gupt_ai.llm.base import ModelNotConfigured, ModelResponseError
from gupt_ai.memory.context import ContextManager
from gupt_ai.models import (
    DispatchResult, InputEvent, IntentDecision, IntentType, SessionState, Source, Turn
)


class InterviewState(TypedDict, total=False):
    event: InputEvent
    session: SessionState
    decision: IntentDecision
    result: DispatchResult
    route: str


ANSWER_INTENTS = {
    IntentType.QUESTION,
    IntentType.FOLLOW_UP,
    IntentType.CODING,
    IntentType.SYSTEM_DESIGN,
    IntentType.RESUME,
}


def build_interview_graph(extractor: QuestionExtractor, answer: AnswerAgent,
                          conversation: ConversationAgent, context: ContextManager):
    def classify(state: InterviewState):
        try:
            decision = extractor.classify(state["event"], state["session"])
            return {"decision": decision}
        except ModelResponseError:
            return {
                "decision": IntentDecision(
                    intent=IntentType.UNKNOWN, confidence=0, reason="Intent model failed"
                ),
                "result": DispatchResult(
                    status="provider_error", response="Intent detection failed."
                ),
            }

    def route(state: InterviewState):
        event, decision = state["event"], state["decision"]
        if "result" in state:
            return {"route": "done"}

        actionable = (
            decision.intent in ANSWER_INTENTS
            and bool(decision.questions)
            and decision.confidence >= 0.5
        )
        if event.source == Source.MICROPHONE:
            # Ignore incomplete, low-confidence, conversational and instruction audio.
            return {"route": "answer" if event.final and actionable else "ignore"}
        return {"route": "answer" if actionable else "conversation"}

    def ignore(state: InterviewState):
        decision = state["decision"]
        return {"result": DispatchResult(
            status="ignored", intent=decision.intent, confidence=decision.confidence,
            classification_reason=decision.reason, questions=decision.questions,
            route="ignore",
        )}

    def run_agent(state: InterviewState, agent, name: str):
        decision = state["decision"]
        attrs = dict(
            intent=decision.intent, confidence=decision.confidence,
            classification_reason=decision.reason, questions=decision.questions,
            route=name,
        )
        try:
            response = agent.run(state["event"], decision, state["session"])
            return {"result": DispatchResult(
                status="completed", blocks=response.blocks,
                response=response.markdown(), **attrs,
            )}
        except ModelNotConfigured:
            return {"result": DispatchResult(
                status="model_not_configured",
                response="Configure an LLM provider to generate answers.", **attrs,
            )}
        except ModelResponseError:
            return {"result": DispatchResult(
                status="provider_error",
                response="The selected AI agent could not complete the request.", **attrs,
            )}

    def remember(state: InterviewState):
        result, event = state["result"], state["event"]
        if result.status != "completed":
            return {}
        session = state["session"].model_copy(deep=True)
        session.recent.append(Turn(
            source=event.source, text=event.text,
            questions=result.questions, answer=result.response,
        ))
        return {"session": context.compact(session)}

    graph = StateGraph(InterviewState)
    graph.add_node("classify", classify)
    graph.add_node("route", route)
    graph.add_node("ignore", ignore)
    graph.add_node("answer", lambda state: run_agent(state, answer, "answer"))
    graph.add_node("conversation", lambda state: run_agent(state, conversation, "conversation"))
    graph.add_node("remember", remember)
    graph.add_edge(START, "classify")
    graph.add_edge("classify", "route")
    graph.add_conditional_edges(
        "route", lambda state: state["route"],
        {"ignore": "ignore", "answer": "answer", "conversation": "conversation", "done": END},
    )
    graph.add_edge("ignore", END)
    graph.add_edge("answer", "remember")
    graph.add_edge("conversation", "remember")
    graph.add_edge("remember", END)
    return graph.compile()
