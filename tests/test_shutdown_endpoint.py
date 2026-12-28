from types import SimpleNamespace

from fastapi.testclient import TestClient

import gupt_ai.api as api


def test_shutdown_requires_parent_process_token(monkeypatch):
    monkeypatch.setenv("GUPT_BACKEND_SHUTDOWN_TOKEN", "parent-secret")
    api.app.state.uvicorn_server = SimpleNamespace(should_exit=False)
    client = TestClient(api.app)

    denied = client.post("/api/system/shutdown", headers={"X-Gupt-Shutdown-Token": "wrong"})
    assert denied.status_code == 403
    assert api.app.state.uvicorn_server.should_exit is False

    accepted = client.post("/api/system/shutdown", headers={"X-Gupt-Shutdown-Token": "parent-secret"})
    assert accepted.status_code == 200
    assert accepted.json() == {"status": "shutting_down"}
    assert api.app.state.uvicorn_server.should_exit is True


def test_shutdown_is_unavailable_without_uvicorn_server(monkeypatch):
    monkeypatch.setenv("GUPT_BACKEND_SHUTDOWN_TOKEN", "parent-secret")
    if hasattr(api.app.state, "uvicorn_server"):
        del api.app.state.uvicorn_server
    response = TestClient(api.app).post(
        "/api/system/shutdown", headers={"X-Gupt-Shutdown-Token": "parent-secret"}
    )
    assert response.status_code == 503
