# GUPT AI

AI assistance and interview orchestration service for GUPT. The Windows native application owns its existing Win32 UI, remote screen capture, remote input, session transport and authenticated screenshot named-pipe server. It starts this repository's FastAPI service locally and sends native-panel chat, screenshot and microphone requests to the service. `desktop/` retains an optional standalone/embedded companion UI for development; it is not the default Windows panel. This repository owns transcription integration, AI orchestration, vision analysis, provider adapters and session context.

> **Implementation status:** The current service provides FastAPI HTTP endpoints, a version-1 batch-audio WebSocket adapter, LangGraph-based interview routing, specialist answer/conversation agents, bounded session context, and configurable LLM/STT adapters. Live partial transcription, token streaming, multi-tenant identity, arbitrary tool execution, and production-grade distributed memory are not implemented in this version.

## 1. Responsibilities and boundaries

GUPT is split into four independently versioned repositories:

| Repository | Owns |
|---|---|
| `project-gupt-windows-app` | Native Windows desktop experience, capture, input, Windows lifecycle and local integrations |
| `project-gupt-mac` | Tauri desktop shell and macOS-side platform integration |
| **`project-gupt-ai`** | LLM orchestration, interview intent/question extraction, agent execution, speech-to-text adapter and session context |
| `project-gupt-common` | Cross-platform protocol definitions, schemas, codecs and shared signaling/relay |

The AI service accepts normalized text events, encoded audio submissions and authorized screenshot uploads. The Windows native panel captures microphone audio and the Windows desktop supplies screenshots through its local capture/IPC implementation. Both payloads are sent to this service, which runs speech-to-text or vision analysis and routes the resulting text through the AI workflow as appropriate. This repository extracts coding problems, proposes/generates solutions and retains text-only coding context for follow-up questions. Common defines cross-repository wire contracts; this repository implements the AI service side of the audio and orchestration contracts.

## 2. High-level architecture

```mermaid
flowchart TD
    W[Windows desktop] -->|HTTP text / audio WebSocket| API[FastAPI API]
    M[macOS Tauri desktop] -->|HTTP text / audio WebSocket| API
    API --> S[InterviewService]
    S --> G[LangGraph interview workflow]
    G --> X[QuestionExtractor]
    X --> R{Input route}
    R -->|Interview question| A[AnswerAgent]
    R -->|General chat / follow-up| C[ConversationAgent]
    A --> CM[ContextManager]
    C --> CM
    CM --> SUM[SummarizerAgent]
    A --> LLM[ModelProvider]
    C --> LLM
    SUM --> LLM
    LLM --> PROVIDER[OpenAI-compatible endpoint]
    API --> STT[Batch transcription adapter]
    STT --> SPEECH[Configured speech endpoint]
    S <--> STORE[MemoryStore / optional SQLite]
    API -->|structured result| W
    API -->|structured result| M
```

### Request lifecycle

1. A desktop client creates or selects a session and may provide a resume, job description, and response instructions.
2. Text input is sent to `POST /orchestrate`. Audio is submitted to `/audio/ws` as ordered binary frames followed by an `audio.end` control message.
3. For audio, the speech adapter transcribes the complete submitted payload. The transcript is converted into the same normalized input-event model used by text requests.
4. The service loads the session state and invokes the LangGraph interview workflow.
5. The question extractor classifies the event, extracts up to the configured question limit, and determines confidence.
6. The graph routes microphone input to an answer path only when it is final, sufficiently confident, and contains an actionable question. Other supported text/chat input follows the conversation path. Non-actionable microphone events can be ignored.
7. The selected specialist generates typed response blocks. The context manager appends the completed turn and compacts older context into a running summary when needed.
8. The API returns a structured result containing status, intent, confidence, route, response text, and (for HTTP) typed presentation blocks and extracted questions.

## 3. Application layers

### FastAPI transport layer — `gupt_ai/api.py`

The API module is the service entry point and exposes:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Health and registered-agent information |
| `POST /config/provider` | Configure the in-memory LLM and STT providers for the running local service |
| `POST /sessions` | Create a session with resume, job-description and instruction context |
| `DELETE /sessions/{session_id}` | Delete a session |
| `POST /orchestrate` | Process a text event and return a rich structured response |
| `POST /screenshots/analyze` | Analyze a raw PNG/JPEG/WebP screenshot with a vision model and retain extracted coding context |
| `WS /audio/ws` | Receive a complete audio submission and return a Common v1 audio result |

The HTTP middleware and WebSocket handshake validate `GUPT_SERVICE_TOKEN` when configured. The Windows native launcher generates a random per-process token, passes it to the managed backend and uses it for loopback HTTP/WebSocket requests. An unset token permits unauthenticated local development only; it is not suitable for an internet-facing deployment. `POST /config/provider` accepts an allow-listed `openai` or `gemini` provider, model ID and credentials, updates the shared provider holder in memory, and never returns the submitted keys.

The audio endpoint preserves the strict Common version-1 result envelope. Windows sends a complete WAV recording (16 kHz, mono, 16-bit PCM) as binary WebSocket data followed by `audio.end`. The service transcribes it, creates an `InputEvent` with `source=microphone`, and calls the same `InterviewService.dispatch()` LangGraph path used by `/orchestrate`; it does not make a second HTTP request to `/orchestrate`. The result returns both transcript and answer. This is batch transcription, not partial/live transcription.

### Application service — `gupt_ai/service.py`

`InterviewService` is the application boundary shared by HTTP, WebSocket, and future desktop adapters. It owns:
- Session creation and deletion.
- Per-session locking around graph execution and state updates.
- Graph construction and invocation.
- Selection of the configured memory store and answer style.

Transport handlers should remain thin; business orchestration belongs in this service and the graph/agent layers.

### LangGraph workflows — `gupt_ai/graph/`

- `interview.py` builds the stateful interview workflow.
- `workflow.py` contains the intent-classification and dynamic agent-registry workflow retained for compatibility and existing tests.

The interview graph has explicit classify, route, ignore, answer, conversation, and remember stages. Its state carries the input event, session snapshot, intent decision, selected route, and dispatch result. This makes routing and state transitions explicit and testable instead of hiding them inside one large prompt.

### Intent and question extraction — `gupt_ai/intents/`

- `extractor.py` uses the configured model to classify the input and extract question candidates, with a baseline fallback for supported simple cases.
- `classifier.py` provides the legacy intent-classifier interface.
- Intent types include conversation, question, follow-up, coding, system design, resume question, instruction, and unknown.

Confidence and source are important: microphone input is treated differently from manually typed chat so that partial or conversational speech does not automatically trigger a full answer.

### Specialist agents — `gupt_ai/agents/`

- **AnswerAgent:** Produces concise interview-style answers using session profile, prior context, extracted questions, and answer-style limits.
- **ConversationAgent:** Handles general conversation, clarifications, and follow-up requests.
- **SummarizerAgent:** Compresses older turns into a running summary to keep the prompt context bounded.
- **AgentRegistry:** A small registry abstraction for intent-to-handler dispatch in the compatibility workflow.

Prompts are maintained separately under `gupt_ai/prompts/`, allowing prompt changes without mixing them into transport code.

### Model-provider abstraction — `gupt_ai/llm/`

Agents depend on the provider interface in llm/base.py, not directly on a vendor SDK. llm/provider.py supplies an HTTPX-based OpenAI Chat Completions-compatible adapter. The FastAPI service wraps it in a thread-safe dynamic provider holder so the authenticated local POST /config/provider endpoint can update the active OpenAI/Gemini-compatible provider at runtime without rebuilding the LangGraph graph. Environment-variable configuration remains available for standalone/development mode.

If no model is configured, the service returns an explicit `model_not_configured` status rather than inventing a model answer. Provider failures are surfaced as controlled service statuses.

### Speech-to-text adapter — `gupt_ai/speech/`

The speech interface separates transcription from the interview graph. The current provider sends the complete audio payload to a configured transcription endpoint. It validates supported content types and limits the returned transcript size. If no STT endpoint is configured, the service returns `speech_to_text_not_configured`.

This is **batch transcription**, not real-time partial STT. Microphone capture and device selection remain desktop responsibilities.

### Session memory — `gupt_ai/memory/`

- `store.py`: process-local `MemoryStore` with bounded session count, expiry and per-session locks; optional `SQLiteStore` for local persistence.
- `context.py`: context budgeting and compaction policy.
- Session profile stores resume, job description and user instructions; recent turns store source, transcript, extracted questions and answer; older context can be summarized.

The default store is in-memory. SQLite persistence is opt-in and currently does not encrypt data at rest.

### Data models — `gupt_ai/models.py`

Pydantic models define normalized input events, intent decisions, response blocks, agent responses, session profiles, turns, session state and dispatch results. These are internal service models; cross-repository JSON and binary contracts remain owned by Common.

## 4. Windows native UI integration and packaging

The default Windows experience keeps the native AI assistant panel in the Windows application (narasimha_dev baseline). The separate Tkinter UI in desktop/main.py is retained for development/alternate use and is not launched by default.

The native Windows lifecycle manager starts this service with --backend-only --port 8765, waits for authenticated /health, and sends an authenticated POST /api/system/shutdown when GUPT exits. The packaged AIInterviewAssistant.exe directory is placed beside Gupt.exe; it is the background AI runtime, not the default panel UI.

The native panel uses these service paths:
- Typed questions: POST /orchestrate.
- Provider/model and credentials: authenticated POST /config/provider.
- Remote screenshot analysis: POST /screenshots/analyze.
- Completed microphone recordings: WS /audio/ws.
- AI conversation lifecycle: POST /sessions and DELETE /sessions/{session_id}.

The native Windows app keeps its AI session ID separate from the 8-character remote-desktop session code. Typed chat, screenshot analysis and microphone questions use the same AI session. Microphone audio is sent as one WAV payload (16 kHz, mono, 16-bit PCM); the service transcribes it and passes the transcript through the same LangGraph dispatch workflow used for typed chat.

The Windows app stores provider credentials with Windows DPAPI and passes them to the authenticated local configuration endpoint. The service keeps the active provider in memory; changing the provider/model does not require restarting the backend. OpenAI and Gemini are selected using the native UI's provider/model selectors.

Build the self-contained Windows backend directory from a Windows machine with Python 3.12:

    py -3.12 -m venv .venv312
    .\.venv312\Scripts\python.exe -m pip install -r requirements.txt pyinstaller
    powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build_windows.ps1

To copy the generated AIInterviewAssistant directory beside the built Gupt.exe, pass the exact directory containing Gupt.exe:

    powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -GuptOutputDir "C:\path\to\Gupt-output"

For standalone/development mode, configure GUPT_LLM_BASE_URL, GUPT_LLM_MODEL, GUPT_LLM_API_KEY and (for microphone questions) GUPT_STT_BASE_URL, GUPT_STT_MODEL, GUPT_STT_API_KEY. These environment variables are fallback configuration; the native Windows integration configures OpenAI/Gemini and speech credentials at runtime through /config/provider.

GUPT_SERVICE_TOKEN is generated per Windows backend launch and inherited by the managed child. When set, normal HTTP and WebSocket requests, including /health, require Authorization: Bearer GUPT_SERVICE_TOKEN. The lifecycle manager sends this header when checking health. The shutdown token is separately generated per backend launch and is not a user setting.

Session memory is in-process by default and is retained while the backend process remains running. GUPT_SESSION_DB opts into SQLite persistence across backend restarts; the SQLite database is not encrypted at rest. The native Windows integration currently does not enable this option by default.

## 5. Repository layout

```text
project-gupt-ai/
├── gupt_ai/
│   ├── agents/          # Answer, conversation, summary and registry abstractions
│   ├── graph/           # LangGraph workflow definitions
│   ├── intents/         # Intent classification and question extraction
│   ├── llm/             # Provider interface and OpenAI-compatible adapter
│   ├── memory/          # Session stores and context compaction
│   ├── prompts/         # Version-controlled agent prompts
│   ├── speech/          # Speech interface and batch transcription adapter
│   ├── api.py           # FastAPI HTTP and WebSocket endpoints
│   ├── models.py        # Internal Pydantic data contracts
│   └── service.py       # Application service / graph composition
├── tests/               # Unit and integration-style service tests
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 5. Local development

### Requirements

- Python 3.11 or newer.
- A virtual environment.
- An OpenAI-compatible chat-completions endpoint for generated answers.
- An optional compatible transcription endpoint for microphone audio.

### Install and run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn gupt_ai.api:app --host 127.0.0.1 --port 8000
```

The API is then available at `http://127.0.0.1:8000`; health check: `GET /health`.

### Configuration

Set environment variables in the process environment or a local, untracked environment file. Never commit real credentials.

| Variable | Description |
|---|---|
| `GUPT_LLM_BASE_URL` | OpenAI-compatible API base URL |
| `GUPT_LLM_MODEL` | Default model identifier |
| `GUPT_LLM_API_KEY` | Optional provider credential |
| `GUPT_LLM_MODEL_INTENT` | Optional intent model override |
| `GUPT_LLM_MODEL_ANSWER` | Optional answer model override |
| `GUPT_LLM_MODEL_CONVERSATION` | Optional conversation model override |
| `GUPT_LLM_MODEL_SUMMARY` | Optional summary model override |
| `GUPT_LLM_MODEL_VISION` | Vision-capable model override used for screenshot analysis; the configured model must accept image input |
| `GUPT_STT_BASE_URL` | Optional transcription API base URL |
| `GUPT_STT_MODEL` | Transcription model identifier |
| `GUPT_STT_API_KEY` | Optional transcription credential |
| `GUPT_ANSWER_MAX_BULLETS` | Maximum bullets in a concise answer (default 5) |
| `GUPT_ANSWER_MAX_BULLET_CHARS` | Maximum characters per answer bullet (default 220) |
| `GUPT_SESSION_DB` | Optional SQLite database path; unset means in-memory |
| `GUPT_SERVICE_TOKEN` | Optional bearer token required by HTTP and WebSocket clients |

For local model servers, use a loopback URL where possible. The provider adapter requires HTTPS for non-loopback endpoints.

### Example API usage

Create a session:

```http
POST /sessions
Content-Type: application/json

{
  "resume": "I built a search system",
  "job_description": "Backend engineer",
  "instructions": "Give concise practice responses"
}
```

Send text to the returned session:

```http
POST /orchestrate
Content-Type: application/json

{
  "session_id": "<returned-session-id>",
  "source": "chat",
  "text": "Explain dependency injection."
}
```

For screenshots, send the image bytes as the raw HTTP request body to `POST /screenshots/analyze` with `Content-Type: image/png`, `image/jpeg`, or `image/webp`. Optional query parameters are `session_id` and `question`. The response returns a session ID, extracted problem/solution, and `/orchestrate` as the follow-up endpoint. Pass the returned session ID with each subsequent `/orchestrate` request or `audio.end` message so follow-up questions use the same coding context. The endpoint accepts images up to 16 MiB and stores extracted text/code only; it does not persist the raw screenshot.

Example:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/screenshots/analyze?question=Solve%20the%20visible%20problem" -H "Content-Type: image/png" --data-binary "@screen.png"
```

For audio, connect to `/audio/ws`, send ordered binary frames, then send a JSON text frame with `type: audio.end`, `protocol_version: 1`, `session_id`, and `content_type`. The exact shared envelope and schema are documented in `project-gupt-common/protocol/audio-streaming.md`.

## 6. Tests

```powershell
python -m pytest -q
```

Tests use deterministic fakes and mocked HTTP transports; the normal test suite should not require paid provider calls. Add tests for new graph branches, provider error paths, context limits, schema validation, and session isolation when changing behavior.

## 7. Security, privacy and operational limits

- Keep the development server bound to loopback. Do not expose it directly to the public internet.
- Configure `GUPT_SERVICE_TOKEN` and terminate TLS at a trusted deployment gateway before remote desktop clients use the service over a network.
- The current service is a local/single-user foundation, not a complete multi-tenant platform. Session IDs are not a substitute for user identity or authorization.
- Model and transcription providers receive the transcript and relevant context sent to them. Use providers approved for the data being processed.
- SQLite is not encrypted at rest; protect the file with operating-system permissions and delete it when no longer required.
- Audio v1 buffers complete submissions, with an 8 MiB and 4096-frame limit in the current API. It is not a partial-transcript or duplex audio protocol.
- Memory budgets are approximate character budgets, not exact tokenizer accounting; summarization is synchronous.
- The service does not execute arbitrary tools or generated code. Screenshot analysis requires a vision-capable OpenAI-compatible chat-completions model; set `GUPT_LLM_MODEL_VISION` when the default model is text-only. The endpoint validates content type, file signature and a 16 MiB request limit, but image decoding/dimension validation and desktop capture/preview wiring remain desktop/integration work. A bounded tool loop and deeper desktop integration are future work.

## 8. Integration contract and roadmap

Common is the source of truth for audio message names, JSON schemas and protocol versioning. Keep the audio endpoint compatible with `schemas/audio-end.schema.json` and `schemas/audio-result.schema.json`. Do not silently add fields to the strict v1 audio response; evolve the schema/version first.

Recommended next steps:
1. Define authenticated service identity and session ownership before multi-user deployment.
2. Version a low-latency partial-transcription protocol before implementing live STT.
3. Add cancellation, interruption and response streaming semantics.
4. Add provider-level timeouts, retries, rate limits and operational metrics.
5. Add cross-repository contract tests driven by Common fixtures.
6. Keep all desktop-specific capture, permission and rendering code in the platform repositories.


## 9. Development update — 23 December 2026

This section records the AI repository changes committed to `mahi_dev_gupt` during the current integration work.

### Standardized Python runtime

Commit: `cefa410` — `chore: standardize AI runtime on Python 3.12`

- Updated `.github/workflows/ci.yml` to install Python 3.12 for the automated test job (previously Python 3.11). The job name now explicitly identifies Python 3.12.
- Updated `.github/workflows/release.yml` to use Python 3.12 when building the Python wheel, keeping CI and release packaging on the same interpreter version.
- Updated `pyproject.toml` so the package declares `requires-python = ">=3.12"`. Python 3.11 is no longer within the declared supported range.
- Added `.venv*/` to `.gitignore` so local virtual-environment directories are not accidentally committed.

### Impact on desktop integration

- This is an AI service runtime and packaging change. It does not change the FastAPI endpoint paths, request/response schemas, LangGraph workflow, agent routing, or Common remote-desktop wire protocol.
- Any environment that installs this package must use Python 3.12 or a newer compatible Python version. Update local development, CI, container and future sidecar packaging environments accordingly.
- The Windows backend process manager and desktop launch configuration must be checked against the exact AI package/runtime being shipped. The Python version update does not automatically configure or package the AI service inside the Windows application.
- The AI service remains independently deployable. A full Windows-to-AI and Mac-to-AI application integration has not yet been demonstrated by this runtime change.

### Validation and remaining work

- The CI workflow is configured to run the tests on Python 3.12; confirm the corresponding GitHub Actions run before treating the runtime migration as verified.
- Recreate local virtual environments using Python 3.12 rather than reusing an environment created with an older interpreter.
- Keep provider credentials outside source control and configure the service token when exposing the API beyond local development.
- Validate the AI HTTP and audio v1 contracts with both desktop clients before enabling microphone-to-AI functionality in a release.

## 10. Architecture review and expanded test coverage

The AI service has the clearest internal separation in the GUPT repositories: API, service, graph, agents, intent extraction, LLM, speech and memory are separate packages. Keep prompts and provider details behind those interfaces. The next maintainability improvement is to make API dependency construction explicit and keep audio/WebSocket transport validation thin. The process-local memory default and optional token authentication are development-oriented limitations, not distributed production guarantees.

The test suite now covers HTTP session lifecycle, request validation, HTTP/WebSocket authentication, malformed and empty audio submissions, transcription failure redaction, transcript limits, memory copy isolation, LRU eviction, TTL expiry, SQLite persistence/capacity and context budget validation. Run it with Python 3.12 using `python -m pytest -q`.

See [Architecture quality review and test strategy](https://github.com/WhiteboxHub/project-gupt-common/blob/mahi_dev_gupt/docs/architecture-quality-review.md) for the cross-repository assessment and remaining provider, concurrency, security and load-test gaps.
