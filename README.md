# Gupt AI

Platform-independent stateful interview practice/assistance core for Windows and macOS.

## Architecture

- FastAPI HTTP and Common v1 batch-audio WebSocket adapters.
- LangGraph workflow: classify/extract → route → answer/conversation → compact state.
- Independent Answer, Conversation and Summarizer agents; prompts in `gupt_ai/prompts/`.
- Provider-independent LLM and speech interfaces with optional OpenAI-compatible HTTP adapters.
- Resume and job description as session context, bounded recent turns and running summary.
- In-memory per-session state by default, optional SQLite persistence.
- Legacy keyword classifier and dynamic registry retained for existing integration tests.

Common owns the wire formats. Windows and macOS own the microphone, device permissions and rendering. The v1 audio result retains the existing strict schema; rich blocks and question extraction are exposed via HTTP until a versioned Common streaming protocol is agreed.

## Run locally

Python 3.11+.

    python -m venv .venv
    pip install -r requirements.txt
    python -m uvicorn gupt_ai.api:app --host 127.0.0.1 --port 8000

Configure a model with environment variables (no credentials in source control):

| Environment variable | Purpose |
| --- | --- |
| GUPT_LLM_BASE_URL | Configured chat-completions-compatible base URL, e.g. http://localhost:11434/v1 |
| GUPT_LLM_MODEL | Model identifier supported by that endpoint |
| GUPT_LLM_API_KEY | Optional provider credential |
| GUPT_LLM_MODEL_INTENT / ANSWER / CONVERSATION / SUMMARY | Optional per-agent model overrides (full names: GUPT_LLM_MODEL_INTENT, GUPT_LLM_MODEL_ANSWER, GUPT_LLM_MODEL_CONVERSATION, GUPT_LLM_MODEL_SUMMARY) |
| GUPT_STT_BASE_URL / GUPT_STT_MODEL / GUPT_STT_API_KEY | Optional batch audio transcription provider |
| GUPT_ANSWER_MAX_BULLETS | Default 5 |
| GUPT_ANSWER_MAX_BULLET_CHARS | Default 220 |
| GUPT_SESSION_DB | Optional path to a local SQLite file; unset uses memory |
| GUPT_SERVICE_TOKEN | Optional bearer token for local HTTP and WebSocket clients |

Without a configured model, the service classifies simple inputs but reports `model_not_configured` rather than fabricating an AI response. Without STT configuration, audio reports `speech_to_text_not_configured`.

## API examples

POST /sessions:

    {"resume":"I built a search system","job_description":"Backend engineer","instructions":"Concise practice responses"}

Use the returned session_id in requests to share context:

POST /orchestrate:

    {"session_id":"<returned-id>","source":"microphone","text":"Explain dependency injection."}

    {"session_id":"<returned-id>","source":"microphone","text":"What are its disadvantages?"}

    {"session_id":"<returned-id>","source":"chat","text":"Show me an example in Python."}

A partial microphone transcript can set `final:false` and will not generate an answer. Rich HTTP responses include extracted questions, agent route, status, Markdown and typed presentation blocks. DELETE /sessions/{session_id} clears session state. Existing /audio/ws buffers ordered audio bytes until audio.end, then transcribes and routes under the supplied session ID.

## Testing

    python -m pytest -q

Provider tests use deterministic fakes and HTTP mock transports; no paid API calls are required.

## Limits and release notes

The current version is a single-user/local development service. Do not expose it publicly or share one token among independent users; multi-tenant identity and authorization are not implemented. Use a trusted model endpoint and authorized audio capture. Configured external providers receive transcript and context; opt-in SQLite stores data unencrypted. Keep the server loopback-bound, or require an authenticated deployment with TLS, and delete sensitive sessions when done. Memory is bounded by approximate character budgets, not exact model tokens. Summary generation is synchronous. Audio v1 supports complete submissions up to 8 MiB and 4096 chunks, not live partial STT or token streaming. No arbitrary tools or generated code are executed. A bounded tool loop and desktop integration remain future milestones.
