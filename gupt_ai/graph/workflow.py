"""LangGraph orchestration workflow."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from gupt_ai.agents.registry import AgentRegistry
from gupt_ai.intents.classifier import IntentClassifier


class OrchestrationState(TypedDict, total=False):
    transcript: str
    intent: str
    confidence: float
    classification_reason: str
    route: str
    response: str
    status: str


def build_orchestrator(classifier: IntentClassifier, registry: AgentRegistry):
    def classify_node(state: OrchestrationState) -> dict:
        result = classifier.classify(state.get("transcript", ""))
        return {"intent": result.name, "confidence": result.confidence,
                "classification_reason": result.reason}

    def route_node(state: OrchestrationState) -> dict:
        # Keep the detected intent in state; route decision is evaluated dynamically.
        return {"route": state.get("intent", "unknown")}

    def execute_agent_node(state: OrchestrationState) -> dict:
        intent_name = state.get("intent", "unknown")
        handler = registry.get(intent_name)
        if handler is None:
            return {"status": "agent_not_configured",
                    "response": f"The intent '{intent_name}' was detected, but no agent is registered for it yet."}
        result = handler(state.get("transcript", ""))
        return {"status": result.status, "response": result.message}

    def fallback_node(state: OrchestrationState) -> dict:
        intent_name = state.get("intent", "unknown")
        if intent_name == "unknown":
            return {"status": "needs_clarification",
                    "response": "I couldn't confidently identify what you need. Could you rephrase that?"}
        return {"status": "agent_not_configured",
                "response": f"I identified '{intent_name}', but no agent is configured for it yet."}

    graph = StateGraph(OrchestrationState)
    graph.add_node("classify_intent", classify_node)
    graph.add_node("select_route", route_node)
    graph.add_node("run_agent", execute_agent_node)
    graph.add_node("fallback", fallback_node)
    graph.add_edge(START, "classify_intent")
    graph.add_edge("classify_intent", "select_route")
    graph.add_conditional_edges(
        "select_route",
        lambda state: "agent" if registry.get(state.get("intent", "unknown")) else "fallback",
        {"agent": "run_agent", "fallback": "fallback"},
    )
    graph.add_edge("run_agent", END)
    graph.add_edge("fallback", END)
    return graph.compile()
