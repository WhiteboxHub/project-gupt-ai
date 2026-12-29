import json
import httpx
import pytest
from fastapi.testclient import TestClient
from gupt_ai.agents.specialists import AnswerAgent, AnswerStyle
from gupt_ai.llm.base import UnconfiguredModel
from gupt_ai.llm.provider import OpenAICompatibleProvider
from gupt_ai.memory.context import ContextPolicy
from gupt_ai.memory.store import SQLiteStore
from gupt_ai.models import InputEvent, IntentDecision, IntentType, SessionProfile, SessionState, Source
from gupt_ai.service import InterviewService


class FakeModel:
    def __init__(self):
        self.calls = []

    def complete(self, *, purpose, system, user):
        data = json.loads(user)
        self.calls.append((purpose, data))
        if purpose == "intent":
            text = data["text"]
            lower = text.lower()
            if lower.strip(" .!?") == "okay":
                intent = "conversation"
                questions = []
            elif "disadvantages" in lower or "explain more" in lower:
                intent = "follow_up"
                questions = [text]
            elif "resume" in lower or "your experience" in lower:
                intent = "resume_question"
                questions = [text]
            elif "system design" in lower or "design a" in lower:
                intent = "system_design"
                questions = [text]
            elif "write code" in lower and "diagram" in lower:
                intent = "instruction"
                questions = [text]
            elif "implement" in lower or "write code" in lower or "binary search" in lower:
                intent = "coding"
                questions = [text]
            else:
                intent = "question"
                questions = [text]
            return json.dumps({"intent": intent, "questions": questions, "confidence": .99})
        if purpose == "answer":
            return json.dumps({"blocks": [{"kind": "bullets", "items": ["First point", "Second point", "Third point"]}]})
        if purpose == "conversation":
            return json.dumps({"blocks": [{"kind": "code", "language": "python", "content": "print(1)"},
                                          {"kind": "diagram", "content": "graph TD; A-->B"}]})
        if purpose == "summary":
            return json.dumps({"summary": "Earlier questions and answers"})
        raise AssertionError(purpose)


def test_microphone_ignores_chatter_and_partial():
    model = FakeModel()
    service = InterviewService(model)
    _, result = service.dispatch(InputEvent(text="okay", source=Source.MICROPHONE))
    assert result.status == "ignored"
    before = len(model.calls)
    _, result = service.dispatch(InputEvent(text="what is", source=Source.MICROPHONE, final=False))
    assert result.status == "ignored" and len(model.calls) == before


def test_answers_are_bullets_and_followup_has_memory_and_resume():
    model = FakeModel()
    service = InterviewService(model, style=AnswerStyle(max_bullets=2))
    sid = service.create_session(SessionProfile(resume="Built a search system"))
    _, first = service.dispatch(InputEvent(text="Explain dependency injection", source=Source.MICROPHONE), sid)
    assert first.status == "completed" and first.route == "answer"
    assert len(first.blocks[0].items) == 2
    _, second = service.dispatch(InputEvent(text="What are its disadvantages?", source=Source.MICROPHONE), sid)
    assert second.intent.value == "follow_up"
    data = [data for purpose, data in model.calls if purpose == "answer"][-1]
    assert data["recent"][0]["text"] == "Explain dependency injection"
    assert data["profile"]["resume"] == "Built a search system"


def test_typed_interview_question_uses_answer_agent():
    model = FakeModel()
    service = InterviewService(model)
    _, result = service.dispatch(InputEvent(text="What is dependency injection?", source=Source.CHAT))
    assert result.route == "answer" and result.status == "completed"
    assert any(purpose == "answer" for purpose, _ in model.calls)
    assert not any(purpose == "conversation" for purpose, _ in model.calls)


@pytest.mark.parametrize("question,intent", [
    ("Implement a Python function for binary search", IntentType.CODING),
    ("Design a distributed job queue system", IntentType.SYSTEM_DESIGN),
    ("What is dependency injection?", IntentType.QUESTION),
    ("What are its disadvantages?", IntentType.FOLLOW_UP),
    ("Tell me about your resume", IntentType.RESUME),
])
def test_typed_actionable_intents_use_answer_agent(question, intent):
    model = FakeModel()
    service = InterviewService(model)
    _, result = service.dispatch(InputEvent(text=question, source=Source.CHAT))
    assert result.status == "completed"
    assert result.route == "answer"
    assert result.intent == intent
    assert any(purpose == "answer" for purpose, _ in model.calls)


def test_general_typed_chat_keeps_conversation_agent():
    service = InterviewService(FakeModel())
    _, result = service.dispatch(InputEvent(text="Write code and draw a diagram"))
    assert result.route == "conversation" and result.status == "completed"
    assert "```python" in result.response and "```mermaid" in result.response
    assert [block.kind for block in result.blocks] == ["code", "diagram"]


def test_answer_agent_preserves_structured_code_blocks():
    class StructuredAnswer:
        def complete(self, *, purpose, system, user):
            assert purpose == "answer"
            return json.dumps({"blocks": [
                {"kind": "bullets", "items": ["Explain the approach"]},
                {"kind": "code", "language": "python", "content": "print('hello')"},
            ]})

    agent = AnswerAgent(StructuredAnswer())
    result = agent.run(
        InputEvent(text="Implement a Python example", source=Source.MICROPHONE),
        IntentDecision(intent=IntentType.CODING, questions=["Implement a Python example"], confidence=.9),
        SessionState(),
    )
    assert [block.kind for block in result.blocks] == ["bullets", "code"]
    assert "print('hello')" in result.markdown()


def test_memory_window_and_summary_are_bounded_and_sessions_isolated():
    model = FakeModel()
    service = InterviewService(model, policy=ContextPolicy(recent_turns=2, recent_chars=2000, summary_chars=100))
    sid = service.create_session(SessionProfile(resume="private resume"))
    for i in range(5):
        service.dispatch(InputEvent(text=f"What is concept {i}?", source=Source.MICROPHONE), sid)
    state = service.store.load(sid)
    assert len(state.recent) == 2 and state.summary == "Earlier questions and answers"
    other = service.create_session(SessionProfile())
    service.dispatch(InputEvent(text="What is a queue?", source=Source.MICROPHONE), other)
    payload = [d for p, d in model.calls if p == "answer"][-1]
    assert payload["profile"]["resume"] == "" and payload["recent"] == []
    service.delete_session(sid)
    assert not service.store.load(sid).recent


def test_no_model_does_not_fake_an_answer():
    service = InterviewService(UnconfiguredModel())
    _, result = service.dispatch(InputEvent(text="What is Python?", source=Source.MICROPHONE))
    assert result.status == "model_not_configured" and result.blocks == []


def test_invalid_model_response_is_handled():
    class Broken:
        def complete(self, **kwargs):
            return "not JSON"
    _, result = InterviewService(Broken()).dispatch(InputEvent(text="Test"))
    assert result.status == "provider_error"


def test_sqlite_can_resume_session_after_service_restart(tmp_path):
    path = tmp_path / "sessions.sqlite3"
    service = InterviewService(FakeModel(), SQLiteStore(path))
    sid = service.create_session(SessionProfile(resume="Resume"))
    service.dispatch(InputEvent(text="What is a stack?", source=Source.MICROPHONE), sid)
    new = InterviewService(FakeModel(), SQLiteStore(path))
    assert new.store.load(sid).profile.resume == "Resume"
    assert len(new.store.load(sid).recent) == 1


def test_openai_compatible_provider_request_without_network():
    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test"
        assert json.loads(request.content)["model"] == "test-model"
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = OpenAICompatibleProvider("http://localhost:8080/v1", "test-model", "test", client=client)
        assert model.complete(purpose="answer", system="system", user="user") == "hello"


def test_http_and_audio_share_session(monkeypatch):
    import gupt_ai.api as api
    model = FakeModel()
    monkeypatch.setattr(api, "service", InterviewService(model))
    class Speech:
        def transcribe(self, audio, content_type):
            return "What is a hash map?"
    monkeypatch.setattr(api, "speech_provider", Speech())
    client = TestClient(api.app)
    sid = client.post("/sessions", json={"resume": "Resume context"}).json()["session_id"]
    with client.websocket_connect("/audio/ws") as ws:
        ws.send_bytes(b"audio")
        ws.send_json({"type": "audio.end", "protocol_version": 1, "session_id": sid, "content_type": "audio/webm"})
        result = ws.receive_json()
    assert result["status"] == "completed" and result["route"] == "answer"
    assert set(result) == {"type", "protocol_version", "session_id", "transcript", "intent", "confidence", "route", "status", "response"}
    chat = client.post("/orchestrate", json={"text": "Explain more", "session_id": sid}).json()
    assert chat["status"] == "completed" and chat["route"] == "answer"
    payload = [d for p, d in model.calls if p == "answer"][-1]
    assert payload["recent"][0]["text"] == "What is a hash map?"
    assert payload["profile"]["resume"] == "Resume context"


def test_audio_size_limit(monkeypatch):
    import gupt_ai.api as api
    monkeypatch.setattr(api, "MAX_AUDIO_BYTES", 4)
    with TestClient(api.app).websocket_connect("/audio/ws") as ws:
        ws.send_bytes(b"12345")
        assert ws.receive_json()["code"] == "audio_too_large"


def test_optional_api_auth(monkeypatch):
    import gupt_ai.api as api
    monkeypatch.setattr(api, "SERVICE_TOKEN", "example")
    client = TestClient(api.app)
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer example"}).status_code == 200
