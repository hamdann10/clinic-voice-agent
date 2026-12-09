"""Standalone text-only REPL for the receptionist brain.

No STT, no TTS, no WebSocket server: every line you type goes straight into
``ReceptionistBrain.respond`` and the assistant's spoken text is streamed back
to the console. Tool calls are printed with their latency so prompt and tool
behaviour can be tested without a browser or a phone call.

Usage:
    python -m app.cli.chat_test
    python -m app.cli.chat_test --caller-phone +919812345678 --store memory

``--store`` defaults to ``memory`` so prompt testing never writes to Google
Calendar or Sheets. Commands: ``quit``, ``exit``, ``:q``, EOF, Ctrl-C.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import traceback
import uuid
from zoneinfo import ZoneInfo

from app.booking.base import build_booking_store
from app.booking.models import BookingStoreError
from app.brain.llm import GroqLLMClient
from app.brain.receptionist import (
    BrainHangupRequested,
    BrainTextDelta,
    BrainToolFinished,
    BrainTurnComplete,
    ConversationState,
    ReceptionistBrain,
)
from app.brain.tools import ToolExecutor
from app.clock import SystemClock
from app.config import (
    ClinicConfig,
    ConfigError,
    IntegrationSettings,
    load_clinic_config,
)
from app.notifications.clinic_bot import ClinicBotBridge
from app.settings import Settings

DEFAULT_CALLER_PHONE = "+919876543210"
QUIT_COMMANDS = {"quit", "exit", ":q"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chat_test",
        description=(
            "Text-only REPL over the clinic receptionist brain "
            "(no audio, no WebSocket)."
        ),
    )
    parser.add_argument(
        "--caller-phone",
        default=DEFAULT_CALLER_PHONE,
        help=(
            "caller ID passed into the turn context like ClientStart "
            f"(default: {DEFAULT_CALLER_PHONE})"
        ),
    )
    parser.add_argument(
        "--store",
        choices=("memory", "google"),
        default="memory",
        help=(
            "booking store to use; memory (default) keeps test turns out of "
            "Google Calendar/Sheets"
        ),
    )
    parser.add_argument(
        "--notify-bridge",
        action="store_true",
        default=False,
        help=(
            "send booking/unbooked notifications to Clinic-Bot (default: off "
            "so local prompt testing never pollutes Railway stats)"
        ),
    )
    return parser


def _ensure_utf8_stdout() -> None:
    """Malayalam must render in Windows Terminal / PowerShell."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(  # type: ignore[attr-defined]
                encoding="utf-8", errors="replace"
            )
        except Exception:  # noqa: BLE001 - best effort on odd consoles
            pass


class _Printer:
    """Streams assistant text while keeping tool lines on their own row."""

    def __init__(self) -> None:
        self._line_open = False

    def text(self, text: str) -> None:
        if not self._line_open:
            print("ASSISTANT: ", end="", flush=True)
            self._line_open = True
        print(text, end=" ", flush=True)

    def tool(self, event: BrainToolFinished) -> None:
        self._close_line()
        ok = str(bool(event.result.get("ok"))).lower()
        payload = json.dumps(
            event.result, ensure_ascii=False, separators=(",", ":")
        )
        print(
            f"TOOL {event.name} ok={ok} latency={event.duration_ms:.1f}ms "
            f"{payload}"
        )

    def finish_turn(self, spoken_text: str) -> None:
        had_streaming_text = self._line_open
        self._close_line()
        if not had_streaming_text and spoken_text.strip():
            print(f"ASSISTANT: {spoken_text}")

    def _close_line(self) -> None:
        if self._line_open:
            print()
            self._line_open = False


async def _run_turn(
    brain: ReceptionistBrain,
    state: ConversationState,
    user_text: str,
    printer: _Printer,
) -> bool:
    """Run one user turn; return True when the model ended the call."""
    hangup_reason: str | None = None
    async for event in brain.respond(state, user_text):
        if isinstance(event, BrainTextDelta):
            printer.text(event.text)
        elif isinstance(event, BrainToolFinished):
            printer.tool(event)
        elif isinstance(event, BrainHangupRequested):
            hangup_reason = event.reason
        elif isinstance(event, BrainTurnComplete):
            printer.finish_turn(event.spoken_text)
            if hangup_reason is None:
                continue
            if event.spoken_text.strip():
                print(f"CALL ENDED reason={hangup_reason}")
            else:
                print(
                    "WARNING: end_call fired with empty spoken text; "
                    "the caller heard no goodbye."
                )
            return True
    return False


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    cfg: ClinicConfig = load_clinic_config(settings.clinic_config_path)
    clock = SystemClock(ZoneInfo(cfg.clinic.timezone))
    store = build_booking_store(settings, cfg, clock)
    session_id = uuid.uuid4().hex[:12]
    tools = ToolExecutor(store, cfg, clock, session_id)
    bridge: ClinicBotBridge | None = None
    if getattr(args, "notify_bridge", False):
        integration = IntegrationSettings()
        bridge = ClinicBotBridge(
            base_url=integration.CLINIC_BOT_URL,
            internal_api_key=integration.INTERNAL_API_KEY,
        )
    brain = ReceptionistBrain(
        GroqLLMClient(settings),
        tools,
        cfg,
        clock,
        clinic_bot_bridge=bridge,
    )
    # Mirrors BrowserWebSocketTransport: blank caller IDs become None.
    caller_phone = (args.caller_phone or "").strip() or None
    state = ConversationState(
        session_id=session_id, caller_phone=caller_phone
    )
    printer = _Printer()

    try:
        brain.start(state)
        print(f"ASSISTANT: {cfg.greeting_ml}")
        print(
            f"store={settings.booking_store} "
            f"caller={caller_phone or 'unknown'}"
        )
        print("Type a line and press Enter; quit / exit / Ctrl-C ends.")

        while True:
            try:
                line = input("YOU: ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            user_text = line.strip()
            if not user_text:
                continue
            if user_text.casefold() in QUIT_COMMANDS:
                break
            if await _run_turn(brain, state, user_text, printer):
                break
        return 0
    finally:
        if bridge is not None:
            await bridge.drain()
        await store.aclose()


def _error_payload(exc: Exception) -> dict:
    return {
        "ok": False,
        "error": getattr(exc, "code", "cli_error"),
        "message": str(exc),
    }


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdout()
    args = build_parser().parse_args(argv)
    try:
        settings = Settings(booking_store=args.store)
        return asyncio.run(_run(args, settings))
    except (BookingStoreError, ConfigError) as exc:
        print(json.dumps(_error_payload(exc), ensure_ascii=False))
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        traceback.print_exc(file=sys.stderr)
        print(json.dumps(_error_payload(exc), ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
