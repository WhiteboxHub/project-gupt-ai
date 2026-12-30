"""HTTP and WebSocket API boundary tests using deterministic fakes."""
import json

import pytest
from fastapi.testclient import TestClient

import gupt_ai.api as api
from gupt_ai.models import SessionProfile
from gupt_ai.service import InterviewService


class FakeModel:
    def complete(self, *, purpose, system, user):
        if purpose == "intent":
            payload = json.loads(user)
            return json.dumps({"intent": "question", "questions": [payload["text"]], "confidence": 0.95})
        if purpose == "answer":
            return json.dumps({"blocks": [{"kind": "text", "content": "A deterministic test answer."}]})
        if purpose == "summary":
            return json.dumps({"summary": "Test summary"})
        if purpose == "conversation":
            return json.dumps({"blocks": [{"kind": "text", "content": "Test conversation"}]})
        raise AssertionError(f"Unexpected model purpose: {purpose}")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "service", InterviewService(FakeModel()))
    monkeypatch.setattr(api, "SERVICE_TOKEN", "")
    monkeypatch.setattr(api, "speech_provider", type("Speech", (), {"transcribe": lambda self, audio, content_type: "What is a queue?"})())
    return TestClient(api.app)


def test_health_contract(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "gupt-ai"
    assert {"answer", "conversation", "summary"}.issubset(response.json()["registered_agents"])


def test_session_create_orchestrate_and_delete(client):
    created = client.post("/sessions", json={"resume": "Python engineer"})
    assert created.status_code == 201
    session_id = created.json()["session_id"]
    result = client.post("/orchestrate", json={"text": "What is a queue?", "source": "microphone", "session_id": session_id})
    assert result.status_code == 200
    assert result.json()["session_id"] == session_id
    assert result.json()["status"] == "completed"
    deleted = client.delete(f"/sessions/{session_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"status": "deleted"}


def test_request_validation_rejects_empty_text_and_invalid_session_id(client):
    assert client.post("/orchestrate", json={"text": ""}).status_code == 422
    assert client.post("/orchestrate", json={"text": "valid", "session_id": "bad session"}).status_code == 422
    assert client.post("/sessions", json={"resume": "x" * 24001}).status_code == 422


def test_http_auth_rejects_missing_and_wrong_token(monkeypatch, client):
    monkeypatch.setattr(api, "SERVICE_TOKEN", "expected-token")
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer expected-token"}).status_code == 200


def test_audio_rejects_malformed_json_and_invalid_end_contract(client):
    with client.websocket_connect("/audio/ws") as ws:
        ws.send_text("not-json")
        assert ws.receive_json()["code"] == "invalid_control_message"
        ws.send_json({"type": "audio.end", "protocol_version": 2, "session_id": "valid-123", "content_type": "audio/webm"})
        assert ws.receive_json()["code"] == "invalid_audio_end"


def test_audio_rejects_empty_payload_and_recovers_for_next_submission(client):
    with client.websocket_connect("/audio/ws") as ws:
        ws.send_json({"type": "audio.end", "protocol_version": 1, "session_id": "session-123", "content_type": "audio/webm"})
        assert ws.receive_json()["code"] == "empty_audio"
        ws.send_bytes(b"audio")
        ws.send_json({"type": "audio.end", "protocol_version": 1, "session_id": "session-123", "content_type": "audio/webm"})
        result = ws.receive_json()
        assert result["status"] == "completed"
        assert result["transcript"] == "What is a queue?"


def test_audio_auth_rejects_unauthorized_websocket(monkeypatch, client):
    monkeypatch.setattr(api, "SERVICE_TOKEN", "expected-token")
    # The server closes the WebSocket during the handshake with policy code 1008.
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/audio/ws"):
            pass
    assert exc.value.code == 1008


def test_audio_transcription_failure_returns_stable_error(client, monkeypatch):
    class BrokenSpeech:
        def transcribe(self, audio, content_type):
            raise RuntimeError("provider internals must not leak")
    monkeypatch.setattr(api, "speech_provider", BrokenSpeech())
    with client.websocket_connect("/audio/ws") as ws:
        ws.send_bytes(b"audio")
        ws.send_json({"type": "audio.end", "protocol_version": 1, "session_id": "session-123", "content_type": "audio/webm"})
        result = ws.receive_json()
    assert result["code"] == "transcription_failed"
    assert "provider internals" not in result["message"]


def test_audio_transcript_size_limit_returns_error(client, monkeypatch):
    monkeypatch.setattr(api, "speech_provider", type("Speech", (), {"transcribe": lambda self, audio, content_type: "x" * 20001})())
    with client.websocket_connect("/audio/ws") as ws:
        ws.send_bytes(b"audio")
        ws.send_json({"type": "audio.end", "protocol_version": 1, "session_id": "session-123", "content_type": "audio/webm"})
        assert ws.receive_json()["code"] == "transcript_too_large"


def test_runtime_provider_configuration_updates_llm_and_speech(monkeypatch, client):
    configured = {}

    class DynamicProvider:
        def configure(self, model):
            configured["model"] = model

    speech_marker = object()
    monkeypatch.setattr(api, "model_provider", DynamicProvider())
    monkeypatch.setattr(
        api, "provider_from_config",
        lambda provider, model, api_key: {"provider": provider, "model": model, "key": api_key},
    )
    monkeypatch.setattr(api, "speech_provider_from_config", lambda key: (configured.update(stt_key=key) or speech_marker))

    response = client.post("/config/provider", json={
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "api_key": "test-gemini-key",
        "stt_api_key": "test-openai-key",
    })

    assert response.status_code == 200
    assert response.json() == {
        "status": "configured",
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "speech_to_text": "configured",
    }
    assert configured["model"] == {
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "key": "test-gemini-key",
    }
    assert configured["stt_key"] == "test-openai-key"
    assert api.speech_provider is speech_marker


def test_runtime_provider_configuration_requires_auth_when_token_enabled(monkeypatch, client):
    monkeypatch.setattr(api, "SERVICE_TOKEN", "private-local-token")
    payload = {"provider": "openai", "model": "gpt-4o", "api_key": "test-key"}
    assert client.post("/config/provider", json=payload).status_code == 401
    response = client.post(
        "/config/provider",
        json=payload,
        headers={"Authorization": "Bearer private-local-token"},
    )
    assert response.status_code == 200


def test_provider_factory_uses_allow_listed_openai_compatible_endpoints():
    from gupt_ai.llm.provider import OpenAICompatibleProvider, provider_from_config

    openai = provider_from_config("openai", "gpt-4o", "openai-test-key")
    gemini = provider_from_config("gemini", "gemini-2.5-flash", "gemini-test-key")
    assert isinstance(openai, OpenAICompatibleProvider)
    assert openai.url == "https://api.openai.com/v1/chat/completions"
    assert isinstance(gemini, OpenAICompatibleProvider)
    assert gemini.url == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    with pytest.raises(ValueError):
        provider_from_config("custom", "model", "key")
