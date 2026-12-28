import json
import base64
import httpx
from fastapi.testclient import TestClient

from gupt_ai.llm.provider import OpenAICompatibleProvider
from gupt_ai.models import InputEvent
from gupt_ai.service import InterviewService


PNG = b"\x89PNG\r\n\x1a\n" + b"fake-image-bytes"


class ScreenshotFakeModel:
    def __init__(self):
        self.calls = []

    def analyze_image(self, *, purpose, system, user, image_data_url):
        self.calls.append(("vision", purpose, user, image_data_url))
        return json.dumps({
            "problem_statement": "Find the second largest distinct number in a list.",
            "programming_language": "python",
            "visible_code": "",
            "constraints": ["Do not sort the input"],
            "interviewer_question": "Write a function to find the second largest number.",
            "proposed_approach": "Track the largest and second-largest distinct values in one pass.",
            "generated_code": "def second_largest(nums):\n    first = second = None\n    for n in nums:\n        if n == first or n == second:\n            continue\n        if first is None or n > first:\n            second, first = first, n\n        elif second is None or n > second:\n            second = n\n    return second",
            "explanation": "Use two variables and scan the list once.",
            "time_complexity": "O(n)",
            "space_complexity": "O(1)",
            "clarification_needed": "",
        })

    def complete(self, *, purpose, system, user):
        payload = json.loads(user)
        self.calls.append((purpose, payload))
        if purpose == "intent":
            text = payload["text"]
            return json.dumps({"intent": "follow_up", "questions": [text], "confidence": .99})
        if purpose == "answer":
            self.answer_payload = payload
            return json.dumps({"blocks": [
                {"kind": "bullets", "items": ["The current solution scans the list once."]},
                {"kind": "code", "language": "python", "content": "def second_largest(nums):\n    return max(set(nums) - {max(nums)})"},
            ]})
        if purpose == "summary":
            return json.dumps({"summary": "Coding interview context retained."})
        raise AssertionError(purpose)


def test_screenshot_analysis_stores_text_context_and_returns_solution():
    model = ScreenshotFakeModel()
    service = InterviewService(model)
    sid, analysis, response = service.analyze_screenshot(PNG, "image/png")

    assert sid
    assert analysis.programming_language == "python"
    assert "def second_largest" in response
    assert "O(n)" in response
    state = service.store.load(sid)
    assert state.coding_context.original_problem.startswith("Find the second")
    assert state.coding_context.latest_code.startswith("def second_largest")
    assert len(state.recent) == 1
    assert "fake-image-bytes" not in state.model_dump_json()


def test_follow_up_receives_original_problem_and_latest_code_then_updates_code():
    model = ScreenshotFakeModel()
    service = InterviewService(model)
    sid, _, _ = service.analyze_screenshot(PNG, "image/png")
    _, result = service.dispatch(InputEvent(text="Can you optimize it?"), sid)

    assert result.status == "completed"
    assert model.answer_payload["coding_context"]["original_problem"].startswith("Find the second")
    assert model.answer_payload["coding_context"]["latest_code"].startswith("def second_largest")
    updated = service.store.load(sid).coding_context.latest_code
    assert "max(set(nums)" in updated


def test_screenshot_api_accepts_raw_image_and_returns_session(monkeypatch):
    import gupt_ai.api as api
    service = InterviewService(ScreenshotFakeModel())
    monkeypatch.setattr(api, "service", service)
    client = TestClient(api.app)
    response = client.post(
        "/screenshots/analyze?question=Write%20the%20solution",
        content=PNG,
        headers={"Content-Type": "image/png"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["session_id"]
    assert "def second_largest" in body["response"]
    assert body["follow_up_endpoint"] == "/orchestrate"
    follow_up = client.post("/orchestrate", json={
        "session_id": body["session_id"], "source": "chat",
        "text": "What is the time complexity of this solution?",
    })
    assert follow_up.status_code == 200
    assert follow_up.json()["status"] == "completed"
    assert service.store.load(body["session_id"]).coding_context.latest_code.startswith("def second_largest")


def test_screenshot_api_rejects_mismatched_and_unsupported_images():
    client = TestClient(__import__("gupt_ai.api", fromlist=["app"]).app)
    wrong_signature = client.post("/screenshots/analyze", content=b"not an image",
                                  headers={"Content-Type": "image/png"})
    unsupported = client.post("/screenshots/analyze", content=PNG,
                               headers={"Content-Type": "image/gif"})
    assert wrong_signature.status_code == 415
    assert unsupported.status_code == 415


def test_vision_provider_sends_multimodal_chat_request():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{\"problem_statement\":\"ok\"}"}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider("http://localhost:8080/v1", "vision-model", client=client)
        result = provider.analyze_image(
            purpose="vision", system="system", user="inspect",
            image_data_url="data:image/png;base64," + base64.b64encode(PNG).decode(),
        )
    assert json.loads(result)["problem_statement"] == "ok"
    user_content = seen["messages"][1]["content"]
    assert user_content[0]["text"] == "inspect"
    assert user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert seen["model"] == "vision-model"
