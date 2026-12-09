from contextlib import asynccontextmanager
import logging
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse
from starlette.staticfiles import StaticFiles

from app import __version__
from app.booking.base import build_booking_store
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
from app.notifications.clinic_bot import ClinicBotBridge
from app.pipeline.metrics import MetricsSink
from app.pipeline.orchestrator import VoiceSession
from app.settings import Settings, get_settings
from app.speech.audio_format import BROWSER_OUTPUT, AudioFormat
from app.speech.filler import FillerBank, filler_path
from app.speech.stt_sarvam import SarvamSTTClient
from app.speech.tts_elevenlabs import ElevenLabsTTSClient
from app.speech.tts_sarvam import SarvamTTSClient, TTSClient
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
    """Fail fast when the configured store is missing what it needs.

    No network calls are made here; only local file existence is checked, and
    inline ``GOOGLE_CREDENTIALS_JSON`` replaces the file on Railway.
    """
    if settings.booking_store == "google":
        if not settings.google_sheet_id:
            raise ConfigError(
                "GOOGLE_SHEET_ID must be set when BOOKING_STORE=google"
            )
        integration = IntegrationSettings()
        if not integration.GOOGLE_CREDENTIALS_JSON.strip():
            if not settings.google_service_account_file.exists():
                raise ConfigError(
                    f"service account file not found: {settings.google_service_account_file}"
                )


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
    integration = IntegrationSettings()
    clinic_bot_bridge = ClinicBotBridge(
        base_url=integration.CLINIC_BOT_URL,
        internal_api_key=integration.INTERNAL_API_KEY,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        # Milestone 4: load the filler bank + shared booking store for sessions.
        app.state.store = build_booking_store(
            settings, cfg, SystemClock(ZoneInfo(CLINIC_TZ))
        )
        app.state.fillers = FillerBank(STATIC_AUDIO_DIR, BROWSER_OUTPUT)
        app.state.fillers.load([filler.id for filler in cfg.fillers])
        for filler_id in CHECKING_FILLER_IDS:
            if filler_path(STATIC_AUDIO_DIR, filler_id, BROWSER_OUTPUT).exists():
                app.state.fillers.load([filler_id])
        yield
        bridge = getattr(app.state, "clinic_bot_bridge", None)
        if bridge is not None:
            await bridge.drain()
        store = getattr(app.state, "store", None)
        if store is not None:
            await store.aclose()

    app = FastAPI(
        title="Clinic Voice Agent",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.cfg = cfg
    app.state.metrics = metrics
    app.state.clinic_bot_bridge = clinic_bot_bridge

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "clinic": cfg.clinic.name,
            "store": settings.booking_store,
        }

    @app.get("/health/ready")
    async def health_ready() -> JSONResponse:
        problems: list[str] = []
        if cfg is None:  # defensive; load_clinic_config always returns or raises
            problems.append("config_not_loaded")
        if settings.booking_store == "google":
            if not settings.google_sheet_id:
                problems.append("google_sheet_id_missing")
            if not settings.google_service_account_file.exists():
                problems.append("service_account_file_missing")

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
        session_id = uuid4().hex[:12]
        executor = ToolExecutor(
            state.store, state.cfg, SystemClock(ZoneInfo(CLINIC_TZ)), session_id
        )
        brain = ReceptionistBrain(
            GroqLLMClient(state.settings),
            executor,
            state.cfg,
            SystemClock(ZoneInfo(CLINIC_TZ)),
            clinic_bot_bridge=state.clinic_bot_bridge,
        )
        transport = BrowserWebSocketTransport(
            websocket,
            {
                f"http://127.0.0.1:{state.settings.port}",
                f"http://localhost:{state.settings.port}",
            },
        )
        session = VoiceSession(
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
            clinic_bot_bridge=state.clinic_bot_bridge,
        )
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
