from gupt_ai.agents.registry import AgentRegistry, AgentResult
from gupt_ai.graph.workflow import build_orchestrator
from gupt_ai.intents.classifier import KeywordIntentClassifier


def test_known_intent_without_agent_returns_not_configured():
    graph = build_orchestrator(KeywordIntentClassifier(), AgentRegistry())
    result = graph.invoke({"transcript": "hello there"})
    assert result["intent"] == "greeting"
    assert result["route"] == "greeting"
    assert result["status"] == "agent_not_configured"


def test_unknown_intent_requests_clarification():
    graph = build_orchestrator(KeywordIntentClassifier(), AgentRegistry())
    result = graph.invoke({"transcript": "blue clouds over seven"})
    assert result["intent"] == "unknown"
    assert result["status"] == "needs_clarification"


def test_registered_agent_is_invoked():
    registry = AgentRegistry()
    registry.register("greeting", lambda text: AgentResult(status="completed", message=f"Handled: {text}"))
    graph = build_orchestrator(KeywordIntentClassifier(), registry)
    result = graph.invoke({"transcript": "hello there"})
    assert result["route"] == "greeting"
    assert result["status"] == "completed"
    assert result["response"] == "Handled: hello there"


def test_agent_can_be_registered_after_graph_is_built():
    registry = AgentRegistry()
    graph = build_orchestrator(KeywordIntentClassifier(), registry)
    registry.register("greeting", lambda text: AgentResult(status="completed", message="Dynamic agent"))
    result = graph.invoke({"transcript": "hello"})
    assert result["status"] == "completed"
    assert result["response"] == "Dynamic agent"
