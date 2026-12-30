"""HTTP and WebSocket entry points. Existing Common v1 audio envelope is preserved."""
import hmac
import json
import os
import re
import secrets
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Literal
from starlette.concurrency import run_in_threadpool
from gupt_ai.llm.base import ModelNotConfigured, ModelResponseError
from gupt_ai.llm.provider import DynamicModelProvider, provider_from_config, provider_from_env
from gupt_ai.models import InputEvent, SessionProfile, Source
from gupt_ai.service import service_from_env
from gupt_ai.speech.base import SpeechToTextNotConfigured, SpeechToTextProvider
from gupt_ai.speech.provider import speech_provider_from_config, speech_provider_from_env

model_provider = DynamicModelProvider(provider_from_env())
service = service_from_env(model_provider)
speech_provider: SpeechToTextProvider = speech_provider_from_env()
app = FastAPI(title="Gupt AI", version="0.2.0")
MAX_AUDIO_BYTES = 8 * 1024 * 1024
MAX_AUDIO_CHUNKS = 4096
MAX_SCREENSHOT_BYTES = 16 * 1024 * 1024
SESSION_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"
SERVICE_TOKEN = os.getenv("GUPT_SERVICE_TOKEN", "")


def authorized(header: str | None) -> bool:
    if not SERVICE_TOKEN:
        return True
    return hmac.compare_digest((header or "").encode(), ("Bearer " + SERVICE_TOKEN).encode())


@app.middleware("http")
async def guard_requests(request: Request, call_next):
    # The local lifecycle shutdown endpoint uses its own per-process secret,
    # supplied by the Windows parent process, rather than the service bearer token.
    if request.url.path != "/api/system/shutdown" and not authorized(request.headers.get("authorization")):
        return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
    return await call_next(request)


class OrchestrationRequest(InputEvent):
    session_id: str | None = Field(default=None, pattern=SESSION_PATTERN)


class ProviderConfigRequest(BaseModel):
    provider: Literal["openai", "gemini"]
    model: str = Field(min_length=1, max_length=120)
    api_key: str = Field(min_length=1, max_length=4096)
    stt_api_key: str = Field(default="", max_length=4096)


@app.post("/config/provider")
def configure_provider(config: ProviderConfigRequest):
    """Update the in-memory LLM/STT provider used by the existing LangGraph agents."""
    global speech_provider
    try:
        configured_model = provider_from_config(config.provider, config.model, config.api_key)
        configured_speech = speech_provider_from_config(config.stt_api_key)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    model_provider.configure(configured_model)
    speech_provider = configured_speech
    return {
        "status": "configured",
        "provider": config.provider,
        "model": config.model,
        "speech_to_text": "configured" if config.stt_api_key else "not_configured",
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": "gupt-ai",
            "registered_agents": ["answer", "conversation", "summary", "screenshot_vision"]}


@app.post("/api/system/shutdown")
def shutdown_backend(request: Request):
    """Request graceful shutdown from the local Windows lifecycle manager."""
    expected = os.getenv("GUPT_BACKEND_SHUTDOWN_TOKEN", "")
    supplied = request.headers.get("x-gupt-shutdown-token", "")
    if not expected or not secrets.compare_digest(supplied, expected):
        raise HTTPException(status_code=403, detail="Forbidden")
    server = getattr(app.state, "uvicorn_server", None)
    if server is None:
        raise HTTPException(status_code=503, detail="Server lifecycle control is unavailable")
    server.should_exit = True
    return {"status": "shutting_down"}


@app.post("/sessions", status_code=201)
def create_session(profile: SessionProfile):
    return {"session_id": service.create_session(profile)}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    service.delete_session(session_id)
    return {"status": "deleted"}


@app.post("/orchestrate")
def orchestrate(request: OrchestrationRequest):
    event = InputEvent(text=request.text, source=request.source, final=request.final)
    session_id, result = service.dispatch(event, request.session_id)
    return {"transcript": event.text, "session_id": session_id, **result.model_dump(mode="json")}


def _image_signature_matches(data: bytes, media_type: str) -> bool:
    if media_type == "image/png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if media_type == "image/jpeg":
        return data.startswith(b"\xff\xd8\xff")
    if media_type == "image/webp":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    return False


@app.post("/screenshots/analyze")
async def analyze_screenshot(request: Request, session_id: str | None = None,
                             question: str = ""):
    if session_id is not None and not re.fullmatch(SESSION_PATTERN, session_id):
        raise HTTPException(status_code=400, detail="Invalid session ID")
    if len(question) > 4000:
        raise HTTPException(status_code=422, detail="Question is too long")
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type not in {"image/png", "image/jpeg", "image/webp"}:
        raise HTTPException(status_code=415, detail="Use image/png, image/jpeg or image/webp.")
    chunks = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_SCREENSHOT_BYTES:
            raise HTTPException(status_code=413, detail="Screenshot exceeds the 16 MiB limit.")
        chunks.append(chunk)
    image = b"".join(chunks)
    if not image or not _image_signature_matches(image, media_type):
        raise HTTPException(status_code=415, detail="Image bytes do not match the declared image type.")
    try:
        sid, analysis, response = await run_in_threadpool(
            service.analyze_screenshot, image, media_type, question, session_id
        )
    except ModelNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ModelResponseError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "session_id": sid,
        "status": "completed",
        "analysis": analysis.model_dump(mode="json"),
        "response": response,
        "follow_up_endpoint": "/orchestrate",
    }


@app.websocket("/audio/ws")
async def audio_websocket(websocket: WebSocket):
    if not authorized(websocket.headers.get("authorization")):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    chunks: list[bytes] = []
    total = 0

    async def send_error(code: str, message: str, session_id: str = "unknown"):
        await websocket.send_json({"type": "audio.result", "protocol_version": 1,
                                   "session_id": session_id, "status": "error", "code": code, "message": message})

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                return
            if message.get("bytes") is not None:
                chunk = message["bytes"]
                total += len(chunk)
                if total > MAX_AUDIO_BYTES or len(chunks) >= MAX_AUDIO_CHUNKS:
                    await send_error("audio_too_large", "Audio submission exceeds the configured limit.")
                    await websocket.close(code=1009)
                    return
                chunks.append(chunk)
                continue
            raw = message.get("text")
            if raw is None:
                continue
            if len(raw) > 8192:
                await send_error("invalid_control_message", "Control message is too large.")
                await websocket.close(code=1009)
                return
            try:
                command = json.loads(raw)
            except json.JSONDecodeError:
                await send_error("invalid_control_message", "Control message must be valid JSON.")
                continue
            if not isinstance(command, dict) or command.get("type") != "audio.end":
                await send_error("unknown_control_message", "Expected an audio.end control message.")
                continue
            sid = command.get("session_id")
            content_type = command.get("content_type")
            if (command.get("protocol_version") != 1 or not isinstance(sid, str) or not re.fullmatch(SESSION_PATTERN, sid)
                    or not isinstance(content_type, str) or not content_type or len(content_type) > 256):
                await send_error("invalid_audio_end", "audio.end requires version 1, session_id and content_type.")
                chunks.clear()
                total = 0
                continue
            audio = b"".join(chunks)
            chunks.clear()
            total = 0
            if not audio:
                await send_error("empty_audio", "No audio frames were received.", sid)
                continue
            try:
                transcript = await run_in_threadpool(speech_provider.transcribe, audio, content_type)
            except SpeechToTextNotConfigured as exc:
                await send_error("speech_to_text_not_configured", str(exc), sid)
                continue
            except Exception:
                await send_error("transcription_failed", "Audio transcription failed.", sid)
                continue
            if not transcript.strip():
                await websocket.send_json({"type": "audio.result", "protocol_version": 1, "session_id": sid,
                                           "status": "ignored", "transcript": "", "intent": "conversation",
                                           "confidence": 1.0, "route": "ignore", "response": ""})
                continue
            if len(transcript) > 20000:
                await send_error("transcript_too_large", "Transcript exceeds the limit.", sid)
                continue
            event = InputEvent(text=transcript, source=Source.MICROPHONE)
            _, result = await run_in_threadpool(service.dispatch, event, sid)
            if result.status in {"provider_error", "model_not_configured"}:
                await send_error(result.status, result.response, sid)
                continue
            body = result.model_dump(mode="json", include={"intent", "confidence", "route", "status", "response"})
            await websocket.send_json({"type": "audio.result", "protocol_version": 1, "session_id": sid,
                                       "transcript": transcript, **body})
    except WebSocketDisconnect:
        return
