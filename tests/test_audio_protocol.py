import json

from fastapi.testclient import TestClient

from gupt_ai.api import app


def test_audio_websocket_uses_common_audio_end_contract():
    client = TestClient(app)
    with client.websocket_connect("/audio/ws") as websocket:
        websocket.send_bytes(b"fake-audio-data")
        websocket.send_text(json.dumps({
            "type": "audio.end",
            "protocol_version": 1,
            "session_id": "test-session-1",
            "content_type": "audio/webm",
        }))
        response = websocket.receive_json()

    assert response["type"] == "audio.result"
    assert response["protocol_version"] == 1
    assert response["session_id"] == "test-session-1"
    assert response["status"] == "error"
    assert response["code"] == "speech_to_text_not_configured"


def test_audio_websocket_rejects_legacy_end_message():
    client = TestClient(app)
    with client.websocket_connect("/audio/ws") as websocket:
        websocket.send_text(json.dumps({"type": "end", "content_type": "audio/webm"}))
        response = websocket.receive_json()

    assert response["type"] == "audio.result"
    assert response["status"] == "error"
    assert response["code"] == "unknown_control_message"
