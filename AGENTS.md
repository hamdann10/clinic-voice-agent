# AGENTS.md — Clinic Voice Agent

## Environment & Constraints

- Native Windows 11, Python `.venv`, 8 GB RAM. NEVER suggest Docker, WSL2, Node.js/React, or local ML models (no local Whisper/TTS/PyTorch).
- Frontend must be pure static HTML/CSS/Vanilla JS served by FastAPI.
- Follow `claude/clinic-voice-agent-SPEC.md` as the single source of truth. Do not upgrade pinned packages across major versions.

## Exact API Contracts

- Sarvam STT: `saaras:v4` (Realtime Streaming WebSocket, `mode="codemix"`, `language_code="ml-IN"`, raw PCM `linear16` 16kHz, with `keyterms`).
- Sarvam TTS: `bulbul:v3` (`language_code="ml-IN"`, default speaker `pooja`, male option `shubh`). Reject `bulbul:v4-flash` + `ml-IN` at startup per spec.
- LLM: Groq API (`openai/gpt-oss-120b`, fallback `openai/gpt-oss-20b`, reasoning effort `low`). Note: `gpt-oss-120b` executes one tool call per turn (no parallel tool calls).

## Architecture Rules

- Strictly separate `AudioTransport`, `VoicePipeline`, and `BookingStore`.
- Enforce "never confirm early" in code, protect in-flight bookings from barge-in cancellation, and tag outbound audio chunks with turn numbers.
- All I/O must be `async`. Never block the FastAPI event loop.
