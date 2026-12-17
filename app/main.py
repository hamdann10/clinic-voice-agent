from contextlib import asynccontextmanager
import logging
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, urlsplit
from uuid import uuid4
from zoneinfo import ZoneInfo

import uvicorn
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response
from starlette.staticfiles import StaticFiles

from app import __version__
from app.booking.clinic_bot_store import ClinicBotStore, normalize_indian_phone
from app.booking.memory_store import InMemoryBookingStore
from app.brain.llm import GroqLLMClient
from app.brain.receptionist import ReceptionistBrain
from app.brain.tools import ToolExecutor
from app.clock import Clock, SystemClock
from app.config import (
    ClinicConfig,
    ConfigError,
    IntegrationSettings,
    load_clinic_config,
)
from app.doctors import merge_doctor_roster
from app.pipeline.metrics import MetricsSink
from app.pipeline.orchestrator import VoiceSession
from app.settings import Settings, get_settings
from app.speech.audio_format import BROWSER_OUTPUT, AudioFormat
from app.speech.filler import FillerBank, filler_path
from app.speech.stt_sarvam import SarvamSTTClient
from app.speech.tts_elevenlabs import ElevenLabsTTSClient
from app.speech.tts_sarvam import SarvamTTSClient, TTSClient
from app.telephony.plivo import (
    PlivoMediaTransport,
    build_answer_xml,
    wait_for_plivo_start,
)
from app.transport.base import TransportClosed
from app.transport.browser_ws import BrowserWebSocketTransport

STATIC_DIR = Path("static")
STATIC_AUDIO_DIR = Path("static") / "audio"
LOG_FILE = Path("logs/app.log")
CLINIC_TZ = "Asia/Kolkata"
# Keep in sync with VoiceSession.CHECKING_CLIP_IDS: extra pre-cached
# "let me check" clips are optional so the app still boots without them.
CHECKING_FILLER_IDS = [f"checking_{index}" for index in range(1, 6)]

logger = logging.getLogger(__name__)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _ascii_log(value: str) -> str:
    """ASCII-safe, length-capped log text (headers are caller-controlled)."""
    return (value or "").encode("ascii", "replace").decode("ascii")[:200]


def _ws_origin_allowed(
    origin: str, host_header: str, allowed: set[str]
) -> bool:
    """Accept same-origin browsers, loopback dev servers and ALLOWED_ORIGINS.

    Railway terminates TLS and forwards the public ``Host`` header while the
    browser still sends ``Origin: https://<public-host>``. Comparing the Origin
    host to that Host header keeps the UI working behind the proxy without
    hardcoding the deployment domain. Only the host is compared: the internal
    scheme (``ws``/``http``) is rewritten by the proxy anyway.
    """
    candidate = (origin or "").strip().rstrip("/")
    if not candidate:
        return False
    normalized = candidate.casefold()
    if normalized in allowed:
        return True
    parsed = urlsplit(normalized)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip()
    if not host:
        return False
    if host in _LOOPBACK_HOSTS:
        return True
    request_host = urlsplit("//" + (host_header or "").strip()).hostname or ""
    return bool(request_host) and host == request_host.casefold()


def _build_tts(
    settings: Settings, cfg: ClinicConfig, fmt: AudioFormat
) -> TTSClient:
    """Pick the TTS vendor from ``TTS_PROVIDER``; only ``.env`` needs to change."""
    if settings.tts_provider == "elevenlabs":
        api_key = settings.elevenlabs_api_key
        if api_key is None:
            raise ConfigError(
                "ELEVENLABS_API_KEY must be set when TTS_PROVIDER=elevenlabs"
            )
        return ElevenLabsTTSClient(
            api_key.get_secret_value(),
            cfg,
            fmt,
            voice_id=settings.elevenlabs_voice_id,
            model_id=settings.elevenlabs_model_id,
        )
    return SarvamTTSClient(
        settings.sarvam_api_key.get_secret_value(), cfg, fmt
    )


def _validate_startup(settings: Settings) -> None:
    """Reject a legacy Google store that is not fully provisioned.

    The production store is now the Railway ``clinic-bot`` single writer, so
    Google credentials are never required. If Railway still carries a stale
    ``BOOKING_STORE=google``, the presence of ``INTERNAL_API_KEY`` in the real
    process environment keeps startup clean and routes traffic to clinic-bot.
    ``BOOKING_STORE=memory`` remains available for offline prompt tests.
    """
    if settings.booking_store != "google":
        return
    if "booking_store" not in settings.model_fields_set:
        return
    if os.getenv("INTERNAL_API_KEY", "").strip():
        return
    if settings.google_sheet_id and settings.google_service_account_file.exists():
        return
    raise ConfigError(
        "BOOKING_STORE=google is no longer supported; use "
        "clinic_bot (default) or memory"
    )


def _build_store(settings: Settings, cfg: ClinicConfig):
    """Return the single-writer store, or the offline memory store in tests."""
    clock = SystemClock(ZoneInfo(CLINIC_TZ))
    if settings.booking_store == "memory":
        return InMemoryBookingStore(cfg, clock)
    integration = IntegrationSettings()
    return ClinicBotStore(
        base_url=integration.clinic_bot_url,
        internal_api_key=integration.internal_api_key,
        cfg=cfg,
    )


async def _apply_remote_roster(store: Any, cfg: ClinicConfig) -> ClinicConfig:
    """Use the active clinic-bot roster when available, else the config rows."""
    fetcher = getattr(store, "fetch_doctors", None)
    if not callable(fetcher):
        return cfg
    try:
        entries = await fetcher()
    except Exception as exc:  # noqa: BLE001 - startup must use the fallback
        logger.warning("doctor_roster_fetch_failed error=%s", type(exc).__name__)
        return cfg
    updated = merge_doctor_roster(cfg, entries)
    if updated is None:
        logger.info("doctor_roster_using_config count=%s", len(cfg.doctors))
        return cfg
    setter = getattr(store, "set_config", None)
    if callable(setter):
        setter(updated)
    logger.info("doctor_roster_loaded count=%s", len(updated.doctors))
    return updated


def _new_session(
    state: Any, transport: Any, session_id: str
) -> VoiceSession:
    """Build one VoiceSession over any AudioTransport (browser or telephony)."""
    executor = ToolExecutor(
        state.store, state.cfg, SystemClock(ZoneInfo(CLINIC_TZ)), session_id
    )
    brain = ReceptionistBrain(
        GroqLLMClient(state.settings),
        executor,
        state.cfg,
        SystemClock(ZoneInfo(CLINIC_TZ)),
        store=state.store,
    )
    return VoiceSession(
        transport=transport,
        stt_factory=lambda fmt: SarvamSTTClient(
            state.settings.sarvam_api_key.get_secret_value(),
            state.cfg,
            fmt,
        ),
        tts_factory=lambda fmt: _build_tts(
            state.settings, state.cfg, fmt
        ),
        brain=brain,
        fillers=state.fillers,
        cfg=state.cfg,
        metrics=state.metrics,
        session_id=session_id,
        max_session_s=state.settings.max_session_seconds,
        store=state.store,
    )


async def _plivo_answer_params(request: Request) -> dict[str, str]:
    """Read Plivo's form body without the optional python-multipart package.

    Plivo posts ``application/x-www-form-urlencoded``; query parameters are
    merged in so the GET variant works for probes and health checks.
    """
    params = {key: value for key, value in request.query_params.items()}
    body = await request.body()
    if body:
        params.update(
            dict(
                parse_qsl(
                    body.decode("utf-8", "replace"),
                    keep_blank_values=True,
                )
            )
        )
    return params


def _configure_logging(settings: Settings) -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, str(settings.log_level).upper(), logging.INFO))
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in root.handlers
    ):
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        root.addHandler(stream_handler)
    if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
        file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        root.addHandler(file_handler)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    cfg: ClinicConfig = load_clinic_config(settings.clinic_config_path)
    _validate_startup(settings)
    _configure_logging(settings)
    metrics = MetricsSink(settings.latency_log_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        # Milestone 4: load the filler bank + shared single-writer store.
        store = _build_store(settings, cfg)
        app.state.store = store
        app.state.cfg = await _apply_remote_roster(store, cfg)
        app.state.fillers = FillerBank(STATIC_AUDIO_DIR, BROWSER_OUTPUT)
        app.state.fillers.load([filler.id for filler in cfg.fillers])
        for filler_id in CHECKING_FILLER_IDS:
            if filler_path(STATIC_AUDIO_DIR, filler_id, BROWSER_OUTPUT).exists():
                app.state.fillers.load([filler_id])
        yield
        store = getattr(app.state, "store", None)
        if store is not None:
            await store.drain()
            await store.aclose()

    app = FastAPI(
        title="Clinic Voice Agent",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.cfg = cfg
    app.state.metrics = metrics

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "clinic": cfg.clinic.name,
            "store": (
                "memory"
                if settings.booking_store == "memory"
                else "clinic_bot"
            ),
        }

    @app.get("/health/ready")
    async def health_ready() -> JSONResponse:
        problems: list[str] = []
        if cfg is None:  # defensive; load_clinic_config always returns or raises
            problems.append("config_not_loaded")

        if not problems:
            missing_fillers = [
                filler.id
                for filler in cfg.fillers
                if not filler_path(STATIC_AUDIO_DIR, filler.id, BROWSER_OUTPUT).exists()
            ]
            if missing_fillers:
                problems.append(
                    "filler_missing:" + ",".join(missing_fillers)
                )

        if problems:
            return JSONResponse(
                status_code=503, content={"ready": False, "problems": problems}
            )
        return JSONResponse(status_code=200, content={"ready": True})

    @app.websocket("/ws")
    async def voice_websocket(websocket: WebSocket) -> None:
        state = websocket.app.state
        origin = (websocket.headers.get("origin") or "").strip()
        host_header = (websocket.headers.get("host") or "").strip()
        if not _ws_origin_allowed(
            origin, host_header, state.settings.allowed_origin_set()
        ):
            logger.warning(
                "ws_origin_rejected origin=%s host=%s",
                _ascii_log(origin),
                _ascii_log(host_header),
            )
            await websocket.close(code=1008, reason="origin")
            return
        session_id = uuid4().hex[:12]
        transport = BrowserWebSocketTransport(websocket, {origin})
        session = _new_session(state, transport, session_id)
        try:
            await session.run()
        except TransportClosed:
            # Handshake rejected (bad origin / missing start) or caller hung up.
            logger.info("session_closed session_id=%s", session_id)
        finally:
            try:
                await transport.close(code=1000, reason="session_end")
            except Exception:  # noqa: BLE001 - best effort on a dead socket
                pass

    @app.get("/telephony/plivo/answer")
    @app.post("/telephony/plivo/answer")
    async def plivo_answer(request: Request) -> Response:
        """Return Plivo XML that streams the call audio to our WebSocket.

        Plivo sends ``From``/``To``/``Direction``/``CallUUID`` as form fields.
        For inbound calls the patient is ``From``; for outbound demo calls the
        patient is the dialed ``To`` number. Either way the number is
        normalized to ``91XXXXXXXXXX`` and passed on the stream URL; the XML
        builder escapes ``&`` to ``&amp;``.
        """
        params = await _plivo_answer_params(request)
        direction = (
            params.get("Direction") or params.get("direction") or ""
        ).strip().casefold()
        phone_key = "To" if direction == "outbound" else "From"
        caller = normalize_indian_phone(
            params.get(phone_key) or params.get(phone_key.lower()) or ""
        )
        call_uuid = (params.get("CallUUID") or params.get("call_uuid") or "").strip()
        host = (request.headers.get("host") or "").strip()
        if not host:
            host = request.url.hostname or "localhost"
        ws_url = (
            f"wss://{host}/ws/plivo"
            f"?caller={quote(caller, safe='')}"
            f"&call_uuid={quote(call_uuid, safe='')}"
        )
        logger.info(
            "plivo_answer call_uuid=%s direction=%s caller_present=%s",
            _ascii_log(call_uuid),
            _ascii_log(direction or "inbound"),
            str(bool(caller)).lower(),
        )
        return Response(
            content=build_answer_xml(ws_url), media_type="application/xml"
        )

    @app.websocket("/ws/plivo")
    async def plivo_websocket(websocket: WebSocket) -> None:
        """Bridge Plivo's bidirectional media stream to a VoiceSession.

        Plivo never sends a browser ``Origin`` header, so no origin gate runs
        here; the stream URL itself is only exposed through the answer XML.
        """
        state = websocket.app.state
        await websocket.accept()
        try:
            start = await wait_for_plivo_start(websocket)
        except TransportClosed:
            logger.warning("plivo_start_rejected")
            try:
                await websocket.close(code=1008, reason="start")
            except Exception:  # noqa: BLE001 - socket may already be gone
                pass
            return
        session_id = uuid4().hex[:12]
        logger.info(
            "plivo_call_started session_id=%s call_id=%s",
            session_id,
            _ascii_log(start.call_id),
        )
        transport = PlivoMediaTransport(websocket, start=start)
        session = _new_session(state, transport, session_id)
        try:
            await session.run()
        except TransportClosed:
            logger.info("session_closed session_id=%s", session_id)
        finally:
            try:
                await transport.close(code=1000, reason="session_end")
            except Exception:  # noqa: BLE001 - best effort on a dead socket
                pass

    # Milestone 4: static UI is served last (API + WS routes take precedence).
    app.mount("/", StaticFiles(directory="static", html=True), name="static")

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
    )
