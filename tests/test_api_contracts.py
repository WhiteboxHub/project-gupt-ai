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
